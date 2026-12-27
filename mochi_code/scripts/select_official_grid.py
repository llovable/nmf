#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OmicsNMF·OmiTrans 격자에서 (암종, 방법, 쌍)마다 검증 z-RMSE 가 가장 낮은 설정을 고른다.

검사 분할 값은 읽지 않는다. 고른 체크포인트를 results/ext/official_tuned/<coh>_s0/ 에 복사하고
(시드 0 은 격자 실행 그대로), 시드 1·2 학습에 쓸 쌍별 설정을 <coh>.cfg.json 으로 남긴다.
모든 격자 점의 검증 값은 official_grid/grid_val.tsv, 고른 것은 official_tuned/selection.tsv.
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent.parent
EXT = HERE / "results" / "ext"
PAIRS = ("rna_to_protein", "protein_to_rna", "rna_to_methyl")
KIND = {"onmf": "omicsnmf", "ot": "omitrans"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", required=True)
    args = ap.parse_args()
    rows = []
    for coh in args.cohorts:
        for d in sorted((EXT / "official_grid" / coh).glob("*_lr*")):
            kind = KIND[d.name.split("_")[0]]
            for pair in PAIRS:
                f = d / kind / f"{pair}.ckpt"
                if not f.is_file():
                    print(f"없음: {f}")
                    continue
                meta = torch.load(f, map_location="cpu", weights_only=False)["meta"]
                rows.append(dict(cohort=coh, method=kind, pair=pair, config=d.name,
                                 val_z_rmse=float(meta["val"]), **{f"hp_{k}": v for k, v in meta["hp"].items()},
                                 ckpt=str(f.relative_to(HERE))))
    grid = pd.DataFrame(rows)
    grid.to_csv(EXT / "official_grid" / "grid_val.tsv", sep="\t", index=False, float_format="%.6g")
    n = grid.groupby(["cohort", "method", "pair"]).size()
    if (n != 9).any():
        print("!! 격자 점이 9개가 아닌 조합:\n", n[n != 9].to_string())
    best = grid.loc[grid.groupby(["cohort", "method", "pair"])["val_z_rmse"].idxmin()].reset_index(drop=True)
    out = EXT / "official_tuned"
    out.mkdir(parents=True, exist_ok=True)
    best.to_csv(out / "selection.tsv", sep="\t", index=False, float_format="%.6g")
    for coh, sub in best.groupby("cohort"):
        cfg = {"omicsnmf": {}, "omitrans": {}}
        for r in sub.itertuples():
            dst = out / f"{coh}_s0" / r.method / f"{r.pair}.ckpt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(HERE / r.ckpt, dst)
            cfg[r.method][r.pair] = ({"lr": r.hp_lr, "M": r.hp_M} if r.method == "omicsnmf"
                                     else {"lr": r.hp_lr, "lambda_dist": r.hp_lambda_dist})
        (out / f"{coh}.cfg.json").write_text(json.dumps(cfg, indent=1))
    print(best.drop(columns="ckpt").to_string(index=False))


if __name__ == "__main__":
    main()
