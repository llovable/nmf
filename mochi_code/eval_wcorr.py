#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""계수 예측 상관: 타깃 층을 통째로 가렸을 때 모형이 예측한 NMF 계수 Ŵ_t 와
참 프로필에서 구한 계수 W_t 의 성분별 Pearson 상관 (환자 축), 성분 k 개 평균.

학습 로그의 wcorr 는 학습 배치(층 무작위 탈락, 칸 15% 가림)에서 잰 값이다. 여기서는
학습에 쓰지 않은 분할(test)과, 비교용으로 train 분할 전체에서 같은 양을 잰다.

    python eval_wcorr.py --data_dir processed_data/gate_brca --cohort brca \
        --runs MOCHI=...c2/brca_s0/nmf_tf_best.ckpt MOCHI-resid=...c3/brca_s0/... \
        --out results/ext/final_wcorr/brca.tsv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_common import MODS, _get
from models_nmf_tf import load_nmf_tf
from train_gate import TripleSplitDataset


@torch.no_grad()
def wcorr(model, tabs, tgt, device, batch_size=256):
    """(성분 평균 상관, 성분별 상관 배열). 타깃 층은 입력에서 뺀다."""
    model.eval()
    n = tabs[tgt].shape[0]
    hat, ref = [], []
    for i in range(0, n, batch_size):
        sl = slice(i, i + batch_size)
        xs = {m: torch.from_numpy(np.asarray(tabs[m][sl], dtype=np.float32)).to(device)
              for m in MODS if m != tgt}
        b = next(iter(xs.values())).size(0)
        present = {m: torch.ones(b, dtype=torch.bool, device=device) for m in MODS}
        present[tgt] = torch.zeros(b, dtype=torch.bool, device=device)
        _, W = model.loo_parts(xs, present, tgt)
        if W is None:
            return np.nan, None
        xt = torch.from_numpy(np.asarray(tabs[tgt][sl], dtype=np.float32)).to(device)
        hat.append(W.cpu().numpy())
        ref.append(model.tokenizers[tgt].encode(xt).cpu().numpy())
    a, b = np.concatenate(hat).astype(np.float64), np.concatenate(ref).astype(np.float64)
    a, b = a - a.mean(0), b - b.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    r = np.where(den > 1e-12, (a * b).sum(0) / np.maximum(den, 1e-12), np.nan)
    return float(np.nanmean(r)), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="이름=ckpt. 같은 이름 반복 = 시드 0,1,2…")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        print("!! CUDA 가 없어 CPU 로 돕니다.")
    train = TripleSplitDataset(args.data_dir, "train")
    data = {"train": {m: _get(train, m) for m in MODS}}
    te = TripleSplitDataset(args.data_dir, "test", stats=train.stats)
    data["test"] = {m: _get(te, m) for m in MODS}
    rows, seen = [], {}
    for item in args.runs:
        name, path = item.split("=", 1)
        seed = seen.get(name, 0)
        seen[name] = seed + 1
        model = load_nmf_tf(path, device)
        for split, tabs in data.items():
            for tgt in MODS:
                r, per = wcorr(model, tabs, tgt, device)
                rows.append({"cohort": args.cohort, "method": name, "seed": seed, "split": split,
                             "modality": tgt, "n": tabs[tgt].shape[0], "wcorr": r,
                             "wcorr_min": np.nan if per is None else float(np.nanmin(per)),
                             "wcorr_max": np.nan if per is None else float(np.nanmax(per)),
                             "ckpt": path})
        print(f"{args.cohort} {name}[{seed}] " + " ".join(
            f"{r['split']}:{r['modality']}={r['wcorr']:.3f}" for r in rows[-6:]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False, float_format="%.6f")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
