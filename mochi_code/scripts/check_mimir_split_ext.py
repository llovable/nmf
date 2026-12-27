#!/usr/bin/env python3
"""MIMIR 2단계 학습 표본 ID 가 검증·검사 ID 와 겹치지 않는지 암종별로 확인한다.

mimir_wrap.train_mimir 와 같은 순서로 MultiOmicDataset 을 만들고, 래퍼가 넘기는
train_idx / val_idx 를 다시 표본 ID 로 되돌려 sample_split.tsv 와 맞춰 본다.
비교용으로 수정 전 방식(정렬된 앞 n_train 개)이 검증·검사 표본을 몇 명 포함했을지도 센다.

    python scripts/check_mimir_split_ext.py --cohorts lgg blca hnsc stad thca \
        --out results/ext/mimir_fixed/leak_check.tsv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import mimir_wrap as mw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    mw._import_mimir_src()
    rows = []
    for coh in args.cohorts:
        d = HERE / "processed_data" / f"gate_{coh}"
        split = pd.read_csv(d / "sample_split.tsv", sep="\t").set_index("sample")["split"]
        tr, stats, _ = mw.frames_from_dir(d, "train")
        va, _, _ = mw.frames_from_dir(d, "val", stats=stats)
        te, _, _ = mw.frames_from_dir(d, "test", stats=stats)
        all_df = {m: pd.concat([tr[m], va[m], te[m]], axis=0) for m in mw.MODS}
        common = list(all_df["rna"].index)
        ds = mw.MultiOmicDataset({m: all_df[m].loc[common] for m in mw.MODS})
        pos = {s: i for i, s in enumerate(ds.common_samples)}
        train_ids = {ds.common_samples[pos[s]] for s in tr["rna"].index}
        val_ids = {ds.common_samples[pos[s]] for s in va["rna"].index}
        f_tr, f_va, f_te = (set(split.index[split == k]) for k in ("train", "val", "test"))
        old = set(ds.common_samples[: len(tr["rna"])])           # 수정 전 방식
        rows.append({
            "cohort": coh, "n_train": len(train_ids), "n_val": len(val_ids), "n_test": len(f_te),
            "phase2_train_equals_split_train": train_ids == f_tr,
            "phase2_val_equals_split_val": val_ids == f_va,
            "train_x_val": len(train_ids & f_va), "train_x_test": len(train_ids & f_te),
            "val_x_test": len(val_ids & f_te),
            "old_rule_train_x_val": len(old & f_va), "old_rule_train_x_test": len(old & f_te),
            "leak_fixed_marker": (HERE / args.out).parent.joinpath(coh, "LEAK_FIXED").is_file(),
        })
    df = pd.DataFrame(rows)
    df.to_csv(HERE / args.out, sep="\t", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
