#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
최종 벤치마크: 한 암종의 test 분할에서 모든 비교 방법을 같은 마스크 위에 놓는다.

세 체제를 잰다.
  block : 오믹스 하나를 통째로 가리고 나머지 둘로 복원 (타깃 셋)
  mcar  : 관측 칸을 무작위로 가림 (비율 여러 개, 마스크 시드 여러 개)
  mnar  : 낮은 값에 가중해 가림 (MIMIR 식)
  lod   : 검출 한계형. 특징마다 낮은 쪽 rate 비율을 전부 가림 (--mechanisms lod 로만 돈다)

비교 방법
  mean, KNN, softImpute, softImpute-concat        (학습 없음. 자기 오믹스 정보만)
  Ridge-1to1, Ridge-2to1, TOBMI-2to1              (교차 오믹스 고전 방법)
  PIMMS-DAE                                       (concat 자기부호화기)
  OmicsNMF-official, OmiTrans-official            (체크포인트가 있을 때만)
  MIMIR                                           (공식 구현, 코호트별 체크포인트)
  --runs 이름=ckpt ... 로 넘긴 NMF-Transformer 모델들. 같은 이름을 여러 번 주면
  시드 반복으로 묶어 평균±표준편차를 낸다. 각 run 의 AE-only 경로도 함께 잰다
  (칸 결측에서만 정의된다).

점수는 가린 칸에서만 z-RMSE(그리고 원척도 RMSE/MAE/R²)를 낸다.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines_self import knn_impute, softimpute_concat, softimpute_per_omics
from eval_common import MODS, PAIRS_1TO1, PAIRS_2TO1, _get, _obs, _stats, masked_metrics
from eval_survival import fit_ridges, load_legacy_optional, tobmi_predict
from mimir_wrap import frames_from_dir, load_mimir, predict_block, predict_values
from missingness import (block_mask, lod_global_mask, lod_mask, lod_soft_mask, lod_train_mask,
                         mcar_mask, mnar_mask)

# 칸 마스크 난수 시드에 더하는 값. mcar·mnar 는 기존 규칙 그대로다.
SEED_OFFSET = {"mcar": 0, "mnar": 17, "lod": 29, "lod_global": 31, "lod_train": 37, "lod_soft": 41}
CELL_MECHS = ("mcar", "mnar", "lod", "lod_global", "lod_train", "lod_soft")
# 규칙이 결정적이라 마스크가 하나뿐인 기전. --mask_seeds 의 첫 값만 돈다.
ONE_MASK = ("lod", "lod_global", "lod_train")
from models_nmf_tf import load_nmf_tf, predict_nmf_tf
from pimms_wrap import PimmsDAE
from train_gate import TripleSplitDataset

SRC_1TO1 = dict(PAIRS_1TO1)
SRC_2TO1 = dict(PAIRS_2TO1)


def pack(tabs):
    return np.concatenate([tabs[m] for m in MODS], 1)


def unpack(X, dims):
    out, i = {}, 0
    for m in MODS:
        out[m] = X[:, i:i + dims[m]]
        i += dims[m]
    return out


def score(name, setting, mechanism, rate, mask_seed, model_seed, missing, ytrue, yhat, masks, stats):
    rows, per = [], {}
    for m in MODS:
        if not masks[m].any():
            continue
        met = masked_metrics(ytrue[m], yhat[m], masks[m], *stats[m])
        per[m] = met
        rows.append(dict(method=name, setting=setting, mechanism=mechanism, rate=rate,
                         mask_seed=mask_seed, model_seed=model_seed, missing=missing,
                         modality=m, **met))
    if per:
        avg = {k: float(np.nanmean([per[m][k] for m in per])) for k in ("mae", "rmse", "r2", "z_rmse")}
        avg["n_cells"] = int(sum(per[m]["n_cells"] for m in per))
        rows.append(dict(method=name, setting=setting, mechanism=mechanism, rate=rate,
                         mask_seed=mask_seed, model_seed=model_seed, missing=missing,
                         modality="avg", **avg))
    return rows


@torch.no_grad()
def ae_only(model, tabs_in, device):
    out = {m: [] for m in MODS}
    n = next(iter(tabs_in.values())).shape[0]
    for i in range(0, n, 64):
        xs = {m: torch.from_numpy(tabs_in[m][i:i + 64]).to(device) for m in MODS}
        own = model.reconstruct_own(xs)
        for m in MODS:
            out[m].append(own[m].cpu().numpy())
    return {m: np.concatenate(v, 0) for m, v in out.items()}


def parse_runs(items):
    runs = []
    counter = {}
    for it in items:
        name, path = it.split("=", 1)
        if not Path(path).is_file():
            print(f"  [건너뜀] {name}: {path} 없음")
            continue
        counter[name] = counter.get(name, 0) + 1
        runs.append((name, counter[name] - 1, path))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--runs", nargs="*", default=[], help="이름=ckpt. 같은 이름 반복 = 시드")
    ap.add_argument("--mimir_dir", default="")
    ap.add_argument("--official_dir", default="")
    ap.add_argument("--rates", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--mask_seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--mechanisms", nargs="+", default=["block", "mcar", "mnar"],
                    choices=["block", *CELL_MECHS])
    ap.add_argument("--baseline_seed", type=int, default=0,
                    help="MIMIR·OmicsNMF·OmiTrans·PIMMS 행의 model_seed 값. 0 이 아니면 PIMMS 학습 전에 "
                         "torch 시드를 이 값으로 준다 (0 은 기존 실행과 같게 시드를 주지 않는다)")
    ap.add_argument("--with_pimms", action="store_true", help="--skip_slow 여도 PIMMS-DAE 는 돈다")
    ap.add_argument("--si_rank", type=int, default=20)
    ap.add_argument("--skip_slow", action="store_true", help="KNN/softImpute/PIMMS 생략")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        print("!! CUDA 가 없어 CPU 로 돕니다. 느립니다. torch 가 CPU 휠인지 확인하세요.")
    t0 = time.time()
    train = TripleSplitDataset(args.data_dir, "train")
    ds = TripleSplitDataset(args.data_dir, args.split, stats=train.stats)
    dims = {"rna": train.rna_f.shape[1], "protein": train.prot_f.shape[1],
            "methyl": train.methy_f.shape[1]}
    print(f"device={device} split={args.split} n_train={len(train)} n_eval={len(ds)} dims={dims}")

    train_tabs = {m: _get(train, m) for m in MODS}
    ytrue = {m: _get(ds, m) for m in MODS}
    obs = {m: _obs(ds, m) for m in MODS}
    stats = {m: _stats(ds, m) for m in MODS}

    tr_frames, stats_df, _ = frames_from_dir(args.data_dir, "train")
    ev_frames = frames_from_dir(args.data_dir, args.split, stats=stats_df)[0]
    columns = {m: tr_frames[m].columns for m in MODS}
    index = ev_frames["rna"].index
    assert len(index) == len(ds), "MIMIR 프레임과 데이터셋 표본 수가 다릅니다"

    print("fitting Ridge (1to1, 2to1)...")
    ridge1, ridge2 = fit_ridges(train)

    onmf, ot = load_legacy_optional(args.official_dir, dims["rna"], dims["protein"],
                                    dims["methyl"], device) if args.official_dir else (None, None)

    mimir = None
    if args.mimir_dir and (Path(args.mimir_dir) / "shared_best.pt").is_file():
        mimir, mimir_mv = load_mimir(args.mimir_dir, device)
        print(f"  불러옴 MIMIR {args.mimir_dir}")
    else:
        print(f"  [건너뜀] MIMIR: {args.mimir_dir or '(경로 없음)'}")

    pimms = None
    bs = args.baseline_seed
    if not args.skip_slow or args.with_pimms:
        if bs:
            torch.manual_seed(bs)
            np.random.seed(bs)
        print("fitting PIMMS-DAE on concat train...")
        pimms = PimmsDAE(device=device)
        va = TripleSplitDataset(args.data_dir, "val", stats=train.stats)
        pimms.fit(pack(train_tabs), pack({m: _get(va, m) for m in MODS}))

    runs = parse_runs(args.runs)
    models = []
    for name, sd, path in runs:
        mdl = load_nmf_tf(path, device)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        models.append((name, sd, mdl, float(ck.get("self_weight", 10.0))))
        print(f"  불러옴 {name}[{sd}] {path}")
    print(f"준비 {time.time() - t0:.0f}s")

    rows = []

    def classical(mechanism, rate, mseed, missing, masks, filled, nan_tabs):
        local = []
        local += score("mean", "none", mechanism, rate, mseed, 0, missing, ytrue,
                       {m: np.zeros_like(ytrue[m]) for m in MODS}, masks, stats)
        local += score("Ridge", "1to1", mechanism, rate, mseed, 0, missing, ytrue,
                       {t: ridge1[t].predict(filled[SRC_1TO1[t]]) for t in MODS}, masks, stats)
        local += score("Ridge", "2to1", mechanism, rate, mseed, 0, missing, ytrue,
                       {t: ridge2[t].predict(np.concatenate([filled[s] for s in SRC_2TO1[t]], 1))
                        for t in MODS}, masks, stats)
        local += score("TOBMI", "2to1", mechanism, rate, mseed, 0, missing, ytrue,
                       {t: tobmi_predict(np.concatenate([train_tabs[s] for s in SRC_2TO1[t]], 1),
                                         train_tabs[t],
                                         np.concatenate([filled[s] for s in SRC_2TO1[t]], 1))
                        for t in MODS}, masks, stats)
        if onmf is not None:
            local += score("OmicsNMF-official", "1to1", mechanism, rate, mseed, bs, missing, ytrue,
                           {t: onmf[t].predict_z(filled[SRC_1TO1[t]]) for t in MODS}, masks, stats)
        if ot is not None:
            local += score("OmiTrans-official", "1to1", mechanism, rate, mseed, bs, missing, ytrue,
                           {t: ot[t].predict(filled[SRC_1TO1[t]]) for t in MODS}, masks, stats)
        if pimms is not None:
            local += score("PIMMS-DAE", "concat", mechanism, rate, mseed, bs, missing, ytrue,
                           unpack(pimms.transform(pack(nan_tabs)), dims), masks, stats)
        if not args.skip_slow:
            if mechanism != "block":
                local += score("KNN", "self", mechanism, rate, mseed, 0, missing, ytrue,
                               knn_impute(nan_tabs), masks, stats)
                local += score("softImpute", "self", mechanism, rate, mseed, 0, missing, ytrue,
                               softimpute_per_omics(nan_tabs, rank=args.si_rank), masks, stats)
            local += score("softImpute-concat", "self", mechanism, rate, mseed, 0, missing, ytrue,
                           softimpute_concat(nan_tabs, rank=args.si_rank, anchor_tabs=train_tabs),
                           masks, stats)
        return local

    # ---------- block ----------
    for tgt in (MODS if "block" in args.mechanisms else ()):
        masks = {m: (block_mask(obs[m]) if m == tgt else np.zeros_like(obs[m], dtype=bool))
                 for m in MODS}
        filled = {m: np.where(masks[m], 0.0, ytrue[m]).astype(np.float32) for m in MODS}
        nan_tabs = {}
        for m in MODS:
            x = ytrue[m].astype(np.float64).copy()
            x[~obs[m]] = np.nan
            x[masks[m]] = np.nan
            nan_tabs[m] = x
        rows += classical("block", 1.0, 0, tgt, masks, filled, nan_tabs)
        if mimir is not None:
            present = {m: pd.DataFrame(nan_tabs[m], index=index, columns=columns[m])
                       for m in MODS if m != tgt}
            hat = {m: filled[m].copy() for m in MODS}
            hat[tgt] = predict_block(mimir, mimir_mv, present, tgt, columns[tgt], index, device)
            rows += score("MIMIR", "shared", "block", 1.0, 0, bs, tgt, ytrue, hat, masks, stats)
        for name, sd, mdl, sw in models:
            hat = predict_nmf_tf(mdl, filled, device, missing=tgt)
            rows += score(name, "nmf-tf", "block", 1.0, 0, sd, tgt, ytrue, hat, masks, stats)
        print(f"[block] missing={tgt} done  {time.time() - t0:.0f}s")

    # ---------- cell ----------
    train_obs = {m: _obs(train, m) for m in MODS}
    for mechanism in [k for k in CELL_MECHS if k in args.mechanisms]:
        for rate in args.rates:
            for mseed in (args.mask_seeds[:1] if mechanism in ONE_MASK else args.mask_seeds):
                rng = np.random.default_rng(20_000 + int(1000 * rate) + mseed
                                            + SEED_OFFSET[mechanism])
                masks = {}
                for m in MODS:
                    if mechanism == "mcar":
                        masks[m] = mcar_mask(obs[m], rate, rng)
                    elif mechanism == "mnar":
                        masks[m] = mnar_mask(ytrue[m], obs[m], rate, rng)
                    elif mechanism == "lod":
                        masks[m] = lod_mask(ytrue[m], obs[m], rate, rng)
                    elif mechanism == "lod_global":
                        mu, sd = stats[m]
                        masks[m] = lod_global_mask(ytrue[m].astype(np.float64) * sd + mu, obs[m], rate)
                    elif mechanism == "lod_train":
                        masks[m] = lod_train_mask(ytrue[m], obs[m], train_tabs[m], train_obs[m], rate)
                    else:
                        masks[m] = lod_soft_mask(ytrue[m], obs[m], rate, rng)
                filled = {m: np.where(masks[m], 0.0, ytrue[m]).astype(np.float32) for m in MODS}
                nan_tabs = {}
                for m in MODS:
                    x = ytrue[m].astype(np.float64).copy()
                    x[~obs[m]] = np.nan
                    x[masks[m]] = np.nan
                    nan_tabs[m] = x
                rows += classical(mechanism, rate, mseed, "cell", masks, filled, nan_tabs)
                if mimir is not None:
                    dfs = {m: pd.DataFrame(nan_tabs[m], index=index, columns=columns[m]) for m in MODS}
                    rows += score("MIMIR", "shared", mechanism, rate, mseed, bs, "cell", ytrue,
                                  predict_values(mimir, mimir_mv, dfs, device), masks, stats)
                for name, sd, mdl, sw in models:
                    hat = predict_nmf_tf(mdl, filled, device, missing=None, self_weight=sw)
                    rows += score(name, "nmf-tf", mechanism, rate, mseed, sd, "cell", ytrue,
                                  hat, masks, stats)
                    rows += score(f"{name}:AE-only", "ae", mechanism, rate, mseed, sd, "cell",
                                  ytrue, ae_only(mdl, filled, device), masks, stats)
                print(f"[{mechanism}] rate={rate:.0%} mask_seed={mseed} done  {time.time() - t0:.0f}s")

    raw = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "eval_raw.tsv", sep="\t", index=False, float_format="%.6f")

    g = ["method", "setting", "mechanism", "rate", "missing", "modality"]
    # 1) 모델 시드로 먼저 평균 (마스크 시드 고정) -> 모델 시드 sd
    by_model = (raw.groupby(g + ["mask_seed"]).agg(z=("z_rmse", "mean"), z_model_sd=("z_rmse", "std"),
                                                    n_model=("model_seed", "nunique"))
                .reset_index())
    summary = (by_model.groupby(g).agg(z_rmse=("z", "mean"), z_mask_sd=("z", "std"),
                                       z_model_sd=("z_model_sd", "mean"),
                                       n_model=("n_model", "max"), n_mask=("mask_seed", "nunique"))
               .reset_index())
    extra = raw.groupby(g).agg(mae=("mae", "mean"), rmse=("rmse", "mean"), r2=("r2", "mean"),
                               n_cells=("n_cells", "mean")).reset_index()
    summary = summary.merge(extra, on=g)
    summary.to_csv(out / "eval_summary.tsv", sep="\t", index=False, float_format="%.4f")

    show = summary[(summary.modality == "avg")].copy()
    show["cond"] = show.apply(lambda r: f"{r.mechanism}:{r.missing}" if r.mechanism == "block"
                              else f"{r.mechanism}@{r.rate:.0%}", axis=1)
    piv = show.pivot_table(index=["method", "setting"], columns="cond", values="z_rmse")
    print("\n=== 평균 z-RMSE (가린 칸만, 낮을수록 좋음) ===")
    print(piv.to_string(float_format=lambda v: f"{v:.3f}", na_rep="-"))
    print(f"\nsaved {out / 'eval_summary.tsv'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
