#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""비교군 학습 시드 1, 2(단계 G)의 평가를 시드 0 벤치마크에 합쳐, 세 시드 요약 파일을 따로 만든다.

    python scripts/merge_baseline_seeds.py
      →  results/ext/seeds3/final_{bench,lod,official,official_lod}_<coh>/eval_{raw,summary}.tsv
      →  results/ext/_all3/   (results/ext/_all 과 같은 링크 묶음, final_bench_<coh> 만 seeds3 를 가리킨다)

기존 결과 폴더는 읽기만 한다. 합치는 대상은 학습이 확률적인 비교군(MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans)뿐이고,
시드 0 파일에 있는 조건(방법, 설정, 기전, 결측률, 마스크 시드, 층)과 똑같은 조건의 시드 1, 2 행만 가져온다.
조건이 하나라도 빠지면 멈춘다. 요약은 eval_final_bench.py 와 같은 식으로 계산한다.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CUR, EXT = ROOT / "results" / "current", ROOT / "results" / "ext"
OUT = EXT / "seeds3"
OLD = ["brca", "luad", "kirc"]
COHS = OLD + ["lgg", "blca", "hnsc", "stad", "thca"]
SEEDED = ["MIMIR", "PIMMS-DAE", "OmicsNMF-official", "OmiTrans-official"]
COND = ["method", "setting", "mechanism", "rate", "mask_seed", "missing", "modality"]
G = ["method", "setting", "mechanism", "rate", "missing", "modality"]


def summarise(raw):
    """eval_final_bench.py 의 요약과 같은 계산."""
    by_model = (raw.groupby(G + ["mask_seed"]).agg(z=("z_rmse", "mean"), z_model_sd=("z_rmse", "std"),
                                                   n_model=("model_seed", "nunique"))
                .reset_index())
    summary = (by_model.groupby(G).agg(z_rmse=("z", "mean"), z_mask_sd=("z", "std"),
                                       z_model_sd=("z_model_sd", "mean"),
                                       n_model=("n_model", "max"), n_mask=("mask_seed", "nunique"))
               .reset_index())
    extra = raw.groupby(G).agg(mae=("mae", "mean"), rmse=("rmse", "mean"), r2=("r2", "mean"),
                               n_cells=("n_cells", "mean")).reset_index()
    return summary.merge(extra, on=G)


def sources(c):
    r = CUR if c in OLD else EXT
    out = [r / f"final_bench_{c}", EXT / f"final_lod_{c}"]
    if c != "brca":      # BRCA 의 OmicsNMF·OmiTrans 시드 0 은 final_bench·final_lod 안에 있다
        out += [EXT / f"final_official_{c}", EXT / f"final_official_lod_{c}"]
    return out


def main():
    log = []
    for c in COHS:
        extra = {k: pd.read_csv(EXT / "seeds" / f"final_bseed_{c}_s{k}" / "eval_raw.tsv", sep="\t") for k in (1, 2)}
        for k, e in extra.items():
            e = e[e.method.isin(SEEDED)]
            assert set(e.model_seed) == {k}, (c, k, set(e.model_seed))
            extra[k] = e
        for src in sources(c):
            raw = pd.read_csv(src / "eval_raw.tsv", sep="\t")
            s0 = raw[raw.method.isin(SEEDED)]
            assert set(s0.model_seed) == {0}, (src, set(s0.model_seed))
            keys = s0[COND].drop_duplicates()
            assert len(keys) == len(s0), f"{src}: 시드 0 조건이 중복됨"
            parts = [raw]
            for k, e in extra.items():
                add = e.merge(keys, on=COND, how="inner")
                assert len(add) == len(keys), f"{src}: 시드 {k} 에 없는 조건 {len(keys) - len(add)}개"
                parts.append(add[raw.columns])
            merged = pd.concat(parts, ignore_index=True)
            d = OUT / src.name
            d.mkdir(parents=True, exist_ok=True)
            merged.to_csv(d / "eval_raw.tsv", sep="\t", index=False, float_format="%.6f")
            # 시드가 없는 방법과 MOCHI 계열의 요약 행은 원래 파일에서 그대로 옮긴다. 원래 요약은 반올림 전 값으로
            # 계산되어, 소수 여섯 자리로 저장된 eval_raw 에서 다시 계산하면 넷째 자리가 0.0001 달라지는 칸이 생긴다.
            old = pd.read_csv(src / "eval_summary.tsv", sep="\t")
            re3 = summarise(merged[merged.method.isin(SEEDED)])
            chk = summarise(raw[~raw.method.isin(SEEDED)]).reset_index(drop=True)
            keep = old[~old.method.isin(SEEDED)].reset_index(drop=True)
            assert keep[G].equals(chk[G]), f"{src}: 요약 행 구성이 다름"
            num = ["z_rmse", "z_mask_sd", "z_model_sd", "mae", "rmse", "r2"]
            dev = (keep[num] - chk[num]).abs().max().max()
            assert dev < 2e-4, f"{src}: 원래 요약과 재계산 값의 차이 {dev}"
            summ = pd.concat([keep, re3[keep.columns]], ignore_index=True).sort_values(G, kind="stable").reset_index(drop=True)
            assert list(summ[G].itertuples(index=False)) == list(old[G].itertuples(index=False)), f"{src}: 행 순서가 다름"
            summ.to_csv(d / "eval_summary.tsv", sep="\t", index=False, float_format="%.4f")
            new = pd.read_csv(d / "eval_summary.tsv", sep="\t")
            assert old[~old.method.isin(SEEDED)].reset_index(drop=True).equals(new[~new.method.isin(SEEDED)].reset_index(drop=True))
            n3 = new[new.method.isin(SEEDED)].n_model
            assert (n3 == 3).all(), f"{src}: 세 시드가 아닌 행 있음"
            log.append((src.relative_to(ROOT), len(raw), len(merged), len(keys)))
            print(f"{src.relative_to(ROOT)}: {len(raw)} → {len(merged)} 행 (시드당 조건 {len(keys)}개)")

    # 여덟 암종 묶음: _all 의 링크를 그대로 두고 final_bench_<coh> 만 세 시드 폴더로 바꾼다
    all3 = EXT / "_all3"
    all3.mkdir(exist_ok=True)
    for p in sorted((EXT / "_all").iterdir()):
        tgt = OUT / p.name if (OUT / p.name).is_dir() and p.name.startswith("final_bench_") else p.resolve()
        link = all3 / p.name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(tgt, target_is_directory=tgt.is_dir())
    print(f"saved {OUT.relative_to(ROOT)}/ ({len(log)} 폴더), {all3.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
