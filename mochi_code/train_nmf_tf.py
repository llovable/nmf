#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NMF-Transformer 학습.

1) 오믹스별 마스크 AE
2) 고정 NMF 토큰 + Transformer LOO + 자기 AE 재구성
조건부 WGAN은 기본으로 끈다 (--gan_to_mse 0). 켜려면 양수를 넘긴다.
조기 종료는 val 블록 z-RMSE.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader

from models import ConditionalCritic
from models_nmf_tf import (
    D_MODEL, K_DEFAULT, MODS, W_HEAD_ACTS, FrozenNMF, NMFTransformerMOCHI, predict_nmf_tf,
)
from models_shared import contrastive_loss, drop_modalities, mask_cells, mse_valid
from train_gate import TripleSplitDataset, build_nmf_basis, nmf_recon_loss
from train_shared import pretrain_aes


def _batch_tensors(batch, device):
    xs = {
        "protein": batch["x_prot"].to(device),
        "rna": batch["x_rna"].to(device),
        "methyl": batch["x_methy"].to(device),
    }
    obs = {
        "protein": (1.0 - batch["m_prot"].to(device)) > 0.5,
        "rna": (1.0 - batch["m_rna"].to(device)) > 0.5,
        "methyl": (1.0 - batch["m_methy"].to(device)) > 0.5,
    }
    return xs, obs


def _gp(D, real, fake, cond, device):
    alpha = torch.rand(real.size(0), 1, device=device).expand_as(real)
    inter = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    out = D(inter, cond)
    grad = torch.autograd.grad(
        out, inter, grad_outputs=torch.ones_like(out),
        create_graph=True, retain_graph=True, only_inputs=True)[0]
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


def _conds(xs, tgt):
    others = [m for m in MODS if m != tgt]
    return torch.cat([xs[m] for m in others], dim=1)


def train_epoch(model, critics, bases, loader, opt_g, opt_d, device,
                mask_p=0.15, drop_p=0.4, lambda_loo=1.5, lambda_con=0.2,
                lambda_nmf=0.1, lambda_w=0.3, alpha=0.5, gan_to_mse=0.1,
                n_critic=1, lambda_gp=10.0, nmf_nonneg=True,
                lambda_cell=0.0, self_weight=10.0):
    model.train()
    for D in critics.values():
        D.train()
    sums = {"total": 0.0, "recon": 0.0, "loo": 0.0, "cell": 0.0, "con": 0.0, "nmf": 0.0,
            "w": 0.0, "wgan": 0.0, "D": 0.0, "wcorr": 0.0}
    n = 0
    n_w_all = 0
    for batch in loader:
        xs, obs = _batch_tensors(batch, device)
        b = xs["rna"].size(0)
        present = {m: torch.ones(b, dtype=torch.bool, device=device) for m in MODS}
        present = drop_modalities(present, drop_p)
        xs_in, extra = {}, {}
        for m in MODS:
            xin, ex = mask_cells(xs[m], obs[m], mask_p)
            xin = torch.where(present[m].view(-1, 1), xin, torch.zeros_like(xin))
            xs_in[m], extra[m] = xin, ex
        present_xs = {m: xs_in[m] for m in MODS if present[m].any()}

        use_gan = gan_to_mse > 0 and b >= 8
        if use_gan:
            for _ in range(n_critic):
                opt_d.zero_grad()
                loss_d = xs["rna"].new_zeros(())
                for tgt in MODS:
                    others = [m for m in MODS if m != tgt]
                    can = present[tgt] & torch.stack([present[m] for m in others], 0).any(0)
                    if can.sum() < 2:
                        continue
                    with torch.no_grad():
                        fake = model.loo_reconstruct(present_xs, present, tgt)[can]
                    real = xs[tgt][can]
                    cond = _conds({m: xs_in[m] for m in MODS}, tgt)[can]
                    D = critics[tgt]
                    loss_d = loss_d + (
                        -(D(real, cond).mean() - D(fake, cond).mean())
                        + lambda_gp * _gp(D, real, fake, cond, device)
                    )
                if loss_d.requires_grad:
                    loss_d.backward()
                    opt_d.step()
                    sums["D"] += float(loss_d.item())

        own = model.reconstruct_own(present_xs)
        rloss, n_r = 0.0, 0
        for m in MODS:
            if m not in own:
                continue
            keep = present[m].view(-1, 1) & obs[m]
            masked = present[m].view(-1, 1) & extra[m]
            overall = mse_valid(own[m], xs[m], keep)
            masked_mse = mse_valid(own[m], xs[m], masked) if masked.any() else overall
            rloss = rloss + alpha * masked_mse + (1.0 - alpha) * overall
            n_r += 1
        rloss = rloss / max(n_r, 1)

        lloss, n_l = 0.0, 0
        wloss, n_w = rloss.new_zeros(()), 0
        hats = {}
        for tgt in MODS:
            others = [m for m in MODS if m != tgt]
            can = present[tgt] & torch.stack([present[m] for m in others], 0).any(0)
            if can.sum() < 1:
                continue
            h_t, W_t = model.loo_parts(present_xs, present, tgt)
            hat = model.decode_target(tgt, h_t, W_t)
            hats[tgt] = (hat, can)
            lloss = lloss + mse_valid(hat[can], xs[tgt][can], obs[tgt][can])
            n_l += 1
            if W_t is not None:
                # 융합 좌표가 타깃의 성분 구성을 맞히도록 감독한다.
                with torch.no_grad():
                    W_ref = model.tokenizers[tgt].encode(xs[tgt])
                wloss = wloss + F.mse_loss(W_t[can], W_ref[can])
                n_w += 1
                n_w_all += 1
                wp, wr = W_t[can], W_ref[can]
                az, bz = wp - wp.mean(0), wr - wr.mean(0)
                den = (az.pow(2).sum(0) * bz.pow(2).sum(0)).sqrt().clamp_min(1e-8)
                sums["wcorr"] += float((az * bz).sum(0).div(den).mean().item())
        # 칸 결측 항. 이게 없으면 두 체제 중 블록만 학습되고, 칸 경로(자기 은닉 +
        # 융합 혼합)는 추론에서 처음 쓰인다. 제목이 Hybrid 인데 손실은 한쪽만
        # 보고 있던 자리다. lambda_cell=0 이면 예전 학습과 완전히 같다.
        closs_cell, n_c = rloss.new_zeros(()), 0
        if lambda_cell > 0:
            for m in MODS:
                if m not in present_xs or not present[m].any():
                    continue
                masked = present[m].view(-1, 1) & extra[m]
                if not masked.any():
                    continue
                hat_c = model.mixed_reconstruct(present_xs, present, m,
                                                self_weight=self_weight)
                closs_cell = closs_cell + mse_valid(hat_c, xs[m], masked)
                n_c += 1
            closs_cell = closs_cell / max(n_c, 1)

        lloss = lloss / max(n_l, 1) if n_l else rloss.new_zeros(())
        wloss = wloss / max(n_w, 1) if n_w else wloss

        nloss = rloss.new_zeros(())
        n_n = 0
        for m, pred in own.items():
            keep = present[m]
            if keep.any():
                nloss = nloss + nmf_recon_loss(pred[keep], bases[m], nonneg=nmf_nonneg)
                n_n += 1
        for tgt, (hat, can) in hats.items():
            if can.any():
                nloss = nloss + nmf_recon_loss(hat[can], bases[tgt], nonneg=nmf_nonneg)
                n_n += 1
        nloss = nloss / max(n_n, 1) if n_n else nloss

        hs = model.encode_h(present_xs)
        # 대조 손실은 공유 절반만 본다. split_latent 가 꺼져 있으면 예전과 같다.
        closs = contrastive_loss(model.alignment_inputs(hs), present)

        g_wgan = rloss.new_zeros(())
        if use_gan and hats:
            for tgt, (hat, can) in hats.items():
                if can.sum() < 2:
                    continue
                cond = _conds({m: xs_in[m] for m in MODS}, tgt)[can]
                g_wgan = g_wgan - critics[tgt](hat[can], cond).mean()
            if g_wgan.abs() > 0:
                target = gan_to_mse * (rloss + lloss).detach().abs()
                g_wgan = (target / g_wgan.detach().abs().clamp_min(1e-8)) * g_wgan

        loss = (rloss + lambda_loo * lloss + lambda_cell * closs_cell
                + lambda_con * closs
                + lambda_nmf * nloss + lambda_w * wloss + g_wgan)
        opt_g.zero_grad()
        loss.backward()
        opt_g.step()
        sums["total"] += float(loss.item())
        sums["recon"] += float(rloss.item())
        sums["loo"] += float(lloss.item())
        sums["cell"] += float(closs_cell.item())
        sums["con"] += float(closs.item())
        sums["nmf"] += float(nloss.item())
        sums["w"] += float(wloss.item())
        sums["wgan"] += float(g_wgan.item()) if torch.is_tensor(g_wgan) else float(g_wgan)
        n += 1
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["wcorr"] = sums["wcorr"] / max(n_w_all, 1) if n else 0.0
    return out


@torch.no_grad()
def block_zrmse(model, ds, device):
    """블록 결측 val 지표. 원래 결측(NaN→0으로 채운 칸)은 채점에서 뺀다.

    예전 판은 전체 칸을 평균해서, NaN을 0으로 채운 자리까지 '맞춘 것'으로
    세었다. 조기 종료 기준이 결측률에 따라 낙관적으로 치우친다.
    """
    tabs = {m: getattr(ds, {"protein": "prot_f", "rna": "rna_f", "methyl": "methy_f"}[m]) for m in MODS}
    obs = {m: getattr(ds, {"protein": "m_prot", "rna": "m_rna", "methyl": "m_methy"}[m]) < 0.5
           for m in MODS}
    per = {}
    for tgt in MODS:
        hat = predict_nmf_tf(model, tabs, device, missing=tgt)
        sel = obs[tgt]
        per[tgt] = float(np.sqrt(np.mean((tabs[tgt][sel] - hat[tgt][sel]) ** 2))) if sel.any() \
            else float("nan")
    per["avg"] = float(np.nanmean([per[t] for t in MODS]))
    return per


@torch.no_grad()
def cell_zrmse(model, ds, device, rate=0.3, seed=0, self_weight=10.0):
    """칸 결측 val 지표. 관측된 칸의 일부를 가리고 자기+융합 혼합으로 복원한다.

    블록 지표(block_zrmse)는 오믹스를 통째로 가리므로 칸 경로를 전혀 쓰지 않는다.
    칸 손실을 켜고 학습하면서 블록 지표로 체크포인트를 고르면 실험이 어긋난다.
    가리는 자리는 시드로 고정해 에폭 간 비교가 흔들리지 않게 한다.
    """
    tabs = {m: getattr(ds, {"protein": "prot_f", "rna": "rna_f", "methyl": "methy_f"}[m]) for m in MODS}
    obs = {m: getattr(ds, {"protein": "m_prot", "rna": "m_rna", "methyl": "m_methy"}[m]) < 0.5
           for m in MODS}
    rng = np.random.default_rng(seed)
    hide = {m: (rng.random(tabs[m].shape) < rate) & obs[m] for m in MODS}
    tabs_in = {m: np.where(hide[m], 0.0, tabs[m]).astype(np.float32) for m in MODS}
    hat = predict_nmf_tf(model, tabs_in, device, missing=None, self_weight=self_weight)
    per = {}
    for m in MODS:
        sel = hide[m]
        per[m] = float(np.sqrt(np.mean((tabs[m][sel] - hat[m][sel]) ** 2))) if sel.any() \
            else float("nan")
    per["avg"] = float(np.nanmean([per[t] for t in MODS]))
    return per


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--data_dir", default=str(here / "processed_data" / "gate_brca"))
    # 최종 모형(c2)의 저장 자리. 보고에 쓴 플래그 전체는 scripts/train_stage5c.sh 에 있다.
    ap.add_argument("--save_dir", default=str(here / "results" / "current" / "lr_stage5c" / "c2" / "brca_s0"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--d_model", type=int, default=D_MODEL)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--epochs1", type=int, default=70)
    ap.add_argument("--epochs2", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--gan_to_mse", type=float, default=0.0,
                    help="0이면 적대항을 끈다. 보고 모형의 기본. 예전 설정은 0.1")
    ap.add_argument("--lambda_nmf", type=float, default=0.1,
                    help="출력단 NMF 재구성 정규화 가중. 로그의 nmf는 이 값을 곱하기 전")
    ap.add_argument("--no_nmf_tokens", action="store_true")
    ap.add_argument("--no_transformer", action="store_true")
    ap.add_argument("--no_lowrank", action="store_true",
                    help="저랭크 NMF 잔차 경로와 계수 보조 손실을 끈다")
    ap.add_argument("--w_from_others", action="store_true",
                    help="융합 z가 아니라 다른 오믹스 은닉에서 W를 예측한다")
    ap.add_argument("--freeze_protein_gamma", action="store_true",
                    help="단백질 저랭크 잔차를 끈다 (오차를 늘리므로)")
    ap.add_argument("--aux_w_only", action="store_true",
                    help="NMF 계수는 보조 손실로만 쓰고 디코더에 더하지 않는다")
    ap.add_argument("--mlp_ae", action="store_true",
                    help="오믹스 AE를 LN+GELU 2단 MLP로 둔다")
    ap.add_argument("--gamma_init", type=float, default=0.3)
    ap.add_argument("--gamma_lr", type=float, default=1e-2,
                    help="저랭크 게이트 gamma 전용 학습률. 본체 lr(3e-4)로는 스칼라 3개가 "
                         "학습 중에 초기값에서 거의 움직이지 못한다")
    ap.add_argument("--gamma_nonneg", action="store_true",
                    help="gamma = softplus(raw)로 두어 음수 게이트를 막는다. "
                         "비음수 성분 해석을 유지하려면 켠다")
    ap.add_argument("--nmf_nonneg", dest="nmf_nonneg", action="store_true", default=True,
                    help="NMF 정규화 손실의 계수 W에 ReLU를 적용한다 (FrozenNMF.encode와 동일 정의)")
    ap.add_argument("--no_nmf_nonneg", dest="nmf_nonneg", action="store_false",
                    help="예전 동작: W에 ReLU를 안 쓴다. 이때 이 항은 NMF가 아니라 "
                         "span(H)로의 선형 사영이다")
    ap.add_argument("--w_head_act", choices=list(W_HEAD_ACTS), default="softplus",
                    help="계수 머리 활성화. 기본 softplus. 예전 체크포인트는 relu")
    ap.add_argument("--lambda_w", type=float, default=0.3)
    ap.add_argument("--lambda_loo", type=float, default=1.5,
                    help="LOO 번역 손실 가중. 로그의 loo는 이 값을 곱하기 전")
    ap.add_argument("--lambda_con", type=float, default=0.2,
                    help="오믹스 대조 손실 가중. 로그의 con은 이 값을 곱하기 전")
    ap.add_argument("--mask_p", type=float, default=0.15,
                    help="칸 마스크 비율. 평가 입력은 0. 번역 경로에도 같이 걸린다")
    ap.add_argument("--drop_p", type=float, default=0.4,
                    help="오믹스 독립 드롭 확률. 평가 블록 결측은 나머지가 항상 둘 다 있다")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="재구성에서 마스킹 칸 MSE 비중")
    # --- 5안 ---
    ap.add_argument("--allow_cpu", action="store_true",
                    help="CUDA 없이 CPU 로 학습한다. 매우 느리므로 기본은 거부다")
    ap.add_argument("--select_on", choices=["block", "cell"], default="block",
                    help="조기 종료·체크포인트 선택 기준. 칸 경로를 재는 실험이면 cell 로 "
                         "둬야 한다. 블록으로 고르면 칸 학습과 선택이 어긋난다")
    ap.add_argument("--cell_rate", type=float, default=0.3,
                    help="칸 val 지표에서 가리는 비율")
    ap.add_argument("--lambda_cell", type=float, default=0.0,
                    help="칸 결측 손실 가중. 0이면 예전과 같고, 칸 경로는 학습되지 않은 채 "
                         "추론에서만 쓰인다. cell_attn / content_tokens 를 재려면 켜야 한다")
    ap.add_argument("--self_weight", type=float, default=10.0,
                    help="칸 결측에서 자기 은닉에 주는 가중. 학습과 추론이 같아야 한다")
    ap.add_argument("--split_latent", action="store_true",
                    help="은닉을 [공유|전용]으로 쪼개고, 오믹스를 건너가는 융합에는 공유 절반만 "
                         "넣는다. 전용 절반은 자기 재구성과 칸 혼합에서만 기울기를 받는다")
    ap.add_argument("--block_mean", action="store_true",
                    help="블록 경로를 평균 융합으로. 이전 측정에서 블록은 평균이 앞섰다 "
                         "(0.831 대 0.860)")
    ap.add_argument("--cell_mean", action="store_true",
                    help="칸 경로도 평균 융합으로. 경로 배치의 대조군용")
    ap.add_argument("--content_tokens", action="store_true",
                    help="성분 토큰을 계수 스칼라가 아니라 인코더(W[j]·H[j])로 만든다. "
                         "기존 인코더를 재사용하므로 새 파라미터가 없다")
    ap.add_argument("--detach_w_head", action="store_true",
                    help="계수 읽기 머리의 기울기를 끊는다. 해석 출력이 재구성을 "
                         "바꿀 수 없음이 구조로 보장된다")
    ap.add_argument("--recon_via_shared", action="store_true",
                    help="자기 재구성도 enc→proj_h→to_h→dec 로 공유 좌표를 지나게 한다 "
                         "(MIMIR 의 hidden→shared→hidden 경로). 기본 off")
    ap.add_argument("--ae_ckpt", default="",
                    help="phase1 AE 가중치(.pt). 있으면 70 epoch 사전학습을 건너뛴다. "
                         "λ_W 스윕처럼 본체만 다른 학습에 쓴다")
    ap.add_argument("--n_train", type=int, default=0,
                    help="0보다 크면 train을 그만큼만 부분표집한다 (소표본 실험용)")
    ap.add_argument("--seed", type=int, default=0,
                    help="초기화·배치 순서 시드. 제거 실험의 재현 변동을 재는 데 쓴다")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit(
            f"CUDA 가 없습니다 (torch {torch.__version__}).\n"
            "  CPU 로도 조용히 돌아가지만 몇 분짜리가 몇 시간이 되고, 로그에는\n"
            "  device=cpu 한 줄만 남아 알아채기 어렵습니다. 그래서 여기서 멈춥니다.\n"
            "  대개 torch 가 CPU 휠로 깔린 경우입니다. requirements.txt 참고:\n"
            "    pip install torch --index-url https://download.pytorch.org/whl/cu124\n"
            "  정말 CPU 로 돌리려면 --allow_cpu 를 주세요.")
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"device={device} seed={args.seed}")
    train_ds = TripleSplitDataset(args.data_dir, "train")
    if 0 < args.n_train < len(train_ds):
        sub = np.random.default_rng(42).choice(len(train_ds), size=args.n_train, replace=False)
        for attr in ("rna_f", "prot_f", "methy_f", "m_rna", "m_prot", "m_methy"):
            setattr(train_ds, attr, getattr(train_ds, attr)[sub])
        print(f"subsampled train to n={len(train_ds)}")
    val_ds = TripleSplitDataset(args.data_dir, "val", stats=train_ds.stats)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    dims = {"rna": train_ds.rna_f.shape[1], "protein": train_ds.prot_f.shape[1],
            "methyl": train_ds.methy_f.shape[1]}
    print(f"n={len(train_ds)}/{len(val_ds)} dims={dims} k={args.k}")

    print("=== fitting train NMF dictionaries ===")
    arrays = {"rna": train_ds.rna_f, "protein": train_ds.prot_f, "methyl": train_ds.methy_f}
    bases = {m: build_nmf_basis(arrays[m], k=args.k, device=device) for m in MODS}
    tokenizers = {
        m: FrozenNMF(bases[m]["H"], bases[m]["shift"], bases[m]["HHt_inv"],
                     bases[m]["w_mean"]) for m in MODS
    }

    print("=== phase1 modality AEs ===")
    ae_kw = {}
    if args.mlp_ae:
        from models_nmf_tf import EncMLP, DecMLP
        ae_kw = dict(make_enc=EncMLP, make_dec=DecMLP)
        print("mlp_ae: LN+GELU 2단 인코더/디코더")
    ae_path = Path(args.ae_ckpt) if args.ae_ckpt else None
    if ae_path and ae_path.exists():
        ae = torch.load(ae_path, map_location="cpu", weights_only=False)
        encs, decs = ae["encs"], ae["decs"]
        print(f"loaded phase1 AE from {ae_path}")
    else:
        encs, decs = pretrain_aes(train_loader, val_loader, dims, device,
                                 epochs=args.epochs1, **ae_kw)

    model = NMFTransformerMOCHI(
        dims, tokenizers, k=args.k, d_model=args.d_model, n_layers=args.n_layers,
        use_nmf_tokens=not args.no_nmf_tokens,
        use_transformer=not args.no_transformer,
        use_lowrank=not args.no_lowrank,
        gamma_init=args.gamma_init,
        gamma_nonneg=args.gamma_nonneg,
        w_head_act=args.w_head_act,
        w_from_others=args.w_from_others,
        freeze_protein_gamma=args.freeze_protein_gamma,
        add_residual=not args.aux_w_only,
        mlp_ae=args.mlp_ae,
        split_latent=args.split_latent,
        block_attn=not args.block_mean,
        cell_attn=not args.cell_mean,
        content_tokens=args.content_tokens,
        detach_w_head=args.detach_w_head,
        recon_via_shared=args.recon_via_shared,
    ).to(device)
    for m in MODS:
        model.encoders[m].load_state_dict(encs[m].state_dict() if hasattr(encs[m], "state_dict") else encs[m])
        model.decoders[m].load_state_dict(decs[m].state_dict() if hasattr(decs[m], "state_dict") else decs[m])

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if not (ae_path and ae_path.exists()):
        torch.save({
            "encs": {m: model.encoders[m].state_dict() for m in MODS},
            "decs": {m: model.decoders[m].state_dict() for m in MODS},
            "dims": dims,
        }, save_dir / "ae_phase1.pt")
        print(f"saved phase1 AE {save_dir / 'ae_phase1.pt'}")

    if args.gan_to_mse > 0:
        critics = {
            "protein": ConditionalCritic(dims["protein"], dims["rna"] + dims["methyl"]).to(device),
            "rna": ConditionalCritic(dims["rna"], dims["protein"] + dims["methyl"]).to(device),
            "methyl": ConditionalCritic(dims["methyl"], dims["rna"] + dims["protein"]).to(device),
        }
        opt_d = Adam([p for D in critics.values() for p in D.parameters()],
                     lr=1e-4, betas=(0.5, 0.9))
    else:
        critics, opt_d = {}, None
    gamma_params = [model.gamma]
    gamma_ids = {id(p) for p in gamma_params}
    body_params = [p for p in model.parameters() if id(p) not in gamma_ids]
    opt_g = Adam(
        [
            {"params": body_params, "lr": 3e-4, "weight_decay": 1e-5},
            {"params": gamma_params, "lr": args.gamma_lr, "weight_decay": 0.0},
        ]
    )

    print("=== phase2 AE-hidden LOO + NMF tokens"
          + (" + WGAN" if args.gan_to_mse > 0 else " (GAN off)") + " ===")
    if args.aux_w_only:
        print("aux_w_only: W는 보조 손실, 디코더에 γWH를 더하지 않음")
    print(f"gamma: init={args.gamma_init} lr={args.gamma_lr} nonneg={args.gamma_nonneg}  "
          f"nmf_loss_nonneg={args.nmf_nonneg}  w_head={args.w_head_act}  "
          f"lambda_w={args.lambda_w} lambda_nmf={args.lambda_nmf}  gan_to_mse={args.gan_to_mse}")
    print(f"5안: split_latent={args.split_latent} block={'mean' if args.block_mean else 'attn'} "
          f"cell={'mean' if args.cell_mean else 'attn'} content_tokens={args.content_tokens} "
          f"detach_w_head={args.detach_w_head} recon_via_shared={args.recon_via_shared}")
    print(f"loss λ: loo={args.lambda_loo} con={args.lambda_con} nmf={args.lambda_nmf} "
          f"w={args.lambda_w} cell={args.lambda_cell}  "
          f"mask_p={args.mask_p} drop_p={args.drop_p} alpha={args.alpha}  "
          f"(로그 recon/loo/con/nmf/w 는 가중 전)")
    best, pat = float("inf"), 0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params G={n_params:,}")
    for ep in range(1, args.epochs2 + 1):
        tr = train_epoch(model, critics, bases, train_loader, opt_g, opt_d, device,
                         mask_p=args.mask_p, drop_p=args.drop_p,
                         lambda_loo=args.lambda_loo, lambda_con=args.lambda_con,
                         lambda_nmf=args.lambda_nmf, lambda_w=args.lambda_w,
                         alpha=args.alpha, gan_to_mse=args.gan_to_mse,
                         nmf_nonneg=args.nmf_nonneg,
                         lambda_cell=args.lambda_cell, self_weight=args.self_weight)
        met = block_zrmse(model, val_ds, device)
        cell_met = (cell_zrmse(model, val_ds, device, rate=args.cell_rate,
                               self_weight=args.self_weight)
                    if args.select_on == "cell" else None)
        score = cell_met["avg"] if cell_met is not None else met["avg"]
        mark = ""
        if score < best:
            best, pat, mark = score, 0, " *"
            torch.save({
                "model": model.state_dict(), "dims": dims, "k": args.k,
                "d_model": args.d_model, "n_heads": 4, "n_layers": args.n_layers,
                "use_nmf_tokens": not args.no_nmf_tokens,
                "use_transformer": not args.no_transformer,
                "use_lowrank": not args.no_lowrank,
                "w_from_others": args.w_from_others,
                "freeze_protein_gamma": args.freeze_protein_gamma,
                "add_residual": not args.aux_w_only,
                "split_latent": args.split_latent,
                "block_attn": not args.block_mean,
                "cell_attn": not args.cell_mean,
                "content_tokens": args.content_tokens,
                "detach_w_head": args.detach_w_head,
                "recon_via_shared": args.recon_via_shared,
                "mlp_ae": args.mlp_ae,
                "gamma_nonneg": args.gamma_nonneg,
                "gamma_init": args.gamma_init,
                "gamma_lr": args.gamma_lr,
                "nmf_nonneg": args.nmf_nonneg,
                "w_head_act": args.w_head_act,
                "lambda_w": args.lambda_w,
                "lambda_nmf": args.lambda_nmf,
                "lambda_cell": args.lambda_cell,
                "self_weight": args.self_weight,
                "lambda_loo": args.lambda_loo,
                "lambda_con": args.lambda_con,
                "mask_p": args.mask_p,
                "drop_p": args.drop_p,
                "alpha": args.alpha,
                "gan_to_mse": args.gan_to_mse,
                "seed": args.seed,
                "n_train": len(train_ds),
                "epoch": ep, "val": met, "val_cell": cell_met,
                "select_on": args.select_on,
            }, save_dir / "nmf_tf_best.ckpt")
        else:
            pat += 1
        print(f"ep {ep:03d} tot={tr['total']:.4f} recon={tr['recon']:.4f} "
              f"loo={tr['loo']:.4f} cell={tr['cell']:.4f} con={tr['con']:.4f} nmf={tr['nmf']:.4f} "
              f"w={tr['w']:.4f} wcorr={tr['wcorr']:.3f} wgan={tr['wgan']:.4f} "
              f"gamma={model.gamma_log()}  "
              f"val zRMSE avg={met['avg']:.4f} "
              f"P={met['protein']:.4f} R={met['rna']:.4f} M={met['methyl']:.4f}"
              + (f"  cell={cell_met['avg']:.4f}" if cell_met is not None else "") + mark)
        if ep > 15 and pat >= args.patience:
            print(f"early stop at {ep}")
            break
    print(f"best val {args.select_on} zRMSE={best:.4f}  saved {save_dir / 'nmf_tf_best.ckpt'}")


if __name__ == "__main__":
    main()
