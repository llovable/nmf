#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""여덟 암종 그림 (원고 틀의 Fig. 2–6). 모양은 paper/final/paper_figs.py 를 그대로 쓴다.

    python paper/final_ext/ext_figs.py      →  paper/final_ext/figures/fig{2..6}_*.{png,pdf}
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "final"))
import ext_data as X          # noqa: E402
import paper_figs as pf       # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
# 그림 안 이름. 결과 파일의 내부 이름(MOCHI = c2, MOCHI-resid = c3)을 원고 이름으로 바꾼다.
ML = {"mean": "Mean", "softImpute-concat": "softImpute-concat", "Ridge-2to1": "Ridge 2→1", "PIMMS-DAE": "PIMMS-DAE",
      "TOBMI-2to1": "TOBMI", "OmicsNMF-official": "OmicsNMF", "OmiTrans-official": "OmiTrans", "MIMIR": "MIMIR",
      "MOCHI": "MOCHI w/o NMF residual", "MOCHI-resid": "MOCHI"}
MODL = {"protein": "Protein (RPPA)", "rna": "RNA", "methyl": "Methylation"}


def main():
    pf.use_style()
    b = X.load_bench()
    b["cohort"] = b.cohort.map(X.U)
    pf.block_dots(b, X.COHS, X.U, ML, MODL, X.MODS, FIG / "fig2_block.png")
    pf.rate_curves(b, X.COHS, X.U, ML, FIG / "fig3_cell_mcar_mnar.png", mechs=["mcar", "mnar"])
    pf.rate_curves(b, X.COHS, X.U, ML, FIG / "fig4_cell_detection_limit.png", mechs=["lod"], ymax=None,
                   show=["mean", "softImpute-concat", "OmicsNMF-official", "Ridge-2to1", "MIMIR", "MOCHI", "MOCHI-resid"])
    pf.cell_ladder(X.load_ladder(), X.COHS, X.U, FIG / "figS_cell_ladder.png")
    ns = []
    for c in X.COHS:
        d = pd.read_csv(X.root(c) / f"final_nsweep_{c}" / "eval_summary.tsv", sep="\t")
        d["cohort"] = X.U[c]
        ns.append(d)
    ntr = dict(zip(X.table_cohorts()["Cohort"], X.table_cohorts()["N train"]))
    pf.nsweep(pd.concat(ns), X.COHS, X.U, ntr, FIG / "fig5_nsweep.png")
    g = X.block_avg(b)
    g = g[g.method.isin(["Ridge-2to1", "MIMIR", "MOCHI-resid"])].rename(columns={"m": "z"})
    g["n"] = g.cohort.map(ntr)
    pf.size_vs_error(g, ML, FIG / "fig6_size_vs_error.png")
    print("saved", sorted(p.name for p in FIG.glob("fig[2-6S]*.png")))


if __name__ == "__main__":
    main()
