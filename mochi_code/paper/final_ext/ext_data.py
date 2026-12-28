#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""확장 실험(여덟 암종, 검출 한계형 MNAR, 계수 예측 상관, OmicsNMF·OmiTrans 추가 암종) 결과를
원고 틀(MOCHI_JBHI_manuscript_frame_261218.docx)의 표 모양으로 읽어 온다.

모든 수치는 결과 파일에서 그대로 읽는다. 표마다 출처 경로를 SOURCES 에 남긴다.
  기존 세 암종  results/current/final_*_<coh>/
  새 다섯 암종  results/ext/final_*_<coh>/
  새 실험       results/ext/final_{lod,ctl_lod,official,official_lod,wcorr}*
  벤치마크      results/ext/seeds3/final_{bench,lod,official,official_lod}_<coh>/  (scripts/merge_baseline_seeds.py)
                위 폴더들의 시드 0 결과에 비교군 학습 시드 1, 2 를 합친 세 시드 요약. MOCHI 와 시드 없는 방법의 행은 원래 파일과 같다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CUR, EXT = ROOT / "results" / "current", ROOT / "results" / "ext"
OLD = ["brca", "luad", "kirc"]
NEW = ["lgg", "blca", "hnsc", "stad", "thca"]
COHS = OLD + NEW
U = {c: c.upper() for c in COHS}
MODS = ["protein", "rna", "methyl"]
MOD_LABEL = {"protein": "Protein", "rna": "RNA", "methyl": "Methylation", "avg": "Average"}

# 원고의 "MOCHI" 가 가리키는 모형. 2026-12-20 결정: c3 (= c2 + 저랭크 NMF 잔차, 결과 파일 이름 MOCHI-resid).
# c2 를 최종 모형으로 되돌리려면 FINAL, NORESID 두 줄만 바꾸면 된다.
FINAL = "MOCHI-resid"
NORESID = "MOCHI"
LABEL = {
    "mean": "Mean", "KNN": "KNN", "softImpute": "softImpute", "softImpute-concat": "softImpute-concat",
    "Ridge-1to1": "Ridge 1→1", "Ridge-2to1": "Ridge 2→1", "TOBMI-2to1": "TOBMI", "PIMMS-DAE": "PIMMS-DAE",
    "OmicsNMF-official": "OmicsNMF", "OmiTrans-official": "OmiTrans", "MIMIR": "MIMIR",
    "MOCHI-noNMF": "MOCHI w/o NMF prior", "MOCHI-noTok": "MOCHI w/o content tokens",
    "MOCHI-meanCell": "MOCHI w/o cell attention",
    NORESID: "MOCHI w/o NMF residual", FINAL: "MOCHI", FINAL + ":AE-only": "MOCHI AE-only",
    "oracle": "Oracle", "observed": "Oracle",
}
MECH_LABEL = {"mcar": "MCAR", "mnar": "Rank-based MNAR", "lod": "Detection-limit MNAR"}
SOURCES = {}
S3 = EXT / "seeds3"      # 확률적 비교군(MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans)을 세 시드로 요약한 벤치마크
STOCHASTIC = ["MIMIR", "PIMMS-DAE", "OmicsNMF-official", "OmiTrans-official"]


def root(c):
    return CUR if c in OLD else EXT


def _read(p):
    p = Path(p)
    return pd.read_csv(p, sep="\t") if p.is_file() else None


def _name(d):
    """Ridge/TOBMI/공식 구현은 method + setting 으로 한 이름을 만든다 (make_tables.read 와 같은 규칙)."""
    d = d.copy()
    two = d.method.isin(["Ridge", "TOBMI"])
    d.loc[two, "method"] = d.loc[two, "method"] + "-" + d.loc[two, "setting"]
    return d


def fmt(m, s=None, d=3, tight=False):
    if m is None or (isinstance(m, float) and not np.isfinite(m)):
        return "–"
    if s is None or not np.isfinite(s):
        return f"{m:.{d}f}"
    return f"{m:.{d}f}±{s:.{d}f}" if tight else f"{m:.{d}f} ± {s:.{d}f}"


def sgn(v, d=4):
    if not np.isfinite(v):
        return "–"
    return ("+" if v >= 0 else "−") + f"{abs(v):.{d}f}"


# ------------------------------------------------------------------ 벤치마크 (블록·MCAR·MNAR·검출 한계)
def load_bench():
    frames = []
    for c in COHS:
        r = root(c)
        d = _read(S3 / f"final_bench_{c}" / "eval_summary.tsv")
        if d is None:
            raise FileNotFoundError(f"{S3}/final_bench_{c} 없음: scripts/merge_baseline_seeds.py 를 먼저 돌린다")
        e = _read(r / f"final_c3_{c}" / "eval_summary.tsv")
        e = e[e.method.isin(["MOCHI-resid", "MOCHI-resid:AE-only"])]
        parts = [d, e]
        lod = _read(S3 / f"final_lod_{c}" / "eval_summary.tsv")
        if lod is not None:
            parts.append(lod)
        # OmicsNMF·OmiTrans 를 따로 평가한 암종 (BRCA 는 final_bench 안에 이미 있다)
        for sub in (f"final_official_{c}", f"final_official_lod_{c}"):
            o = _read(S3 / sub / "eval_summary.tsv")
            if o is not None:
                parts.append(o[o.method.isin(["OmicsNMF-official", "OmiTrans-official"])])
        d = _name(pd.concat(parts, ignore_index=True))
        d["cohort"] = c
        frames.append(d)
    b = pd.concat(frames, ignore_index=True)
    b["z_sd"] = b[["z_mask_sd", "z_model_sd"]].fillna(0).pow(2).sum(1).pow(0.5)
    b.loc[b.n_model.fillna(1) <= 1, "z_sd"] = np.nan
    bad = b[b.method.isin(STOCHASTIC) & (b.n_model != 3)]
    assert bad.empty, f"세 시드가 아닌 비교군 행 {len(bad)}개"
    return b


def _wide(g, rows, tight=True):
    """g: 열 method, cohort, m, sd → 행 = 방법, 열 = 암종."""
    out = []
    for key in rows:
        row = {"Method": LABEL.get(key, key)}
        for c in COHS:
            s = g[(g.method == key) & (g.cohort == c)]
            row[U[c]] = fmt(s.m.iloc[0], s.sd.iloc[0], tight=tight) if len(s) else "–"
        out.append(row)
    return pd.DataFrame(out)


def table_cohorts():
    rows = []
    for c in COHS:
        d = ROOT / "processed_data" / f"gate_{c}"
        sp = pd.read_csv(d / "sample_split.tsv", sep="\t")["split"].value_counts()
        fs = pd.read_csv(d / "feature_summary.tsv", sep="\t").set_index("modality")
        rows.append({"Cohort": U[c], "N total": int(sp.sum()), "N train": int(sp["train"]),
                     "N validation": int(sp["val"]), "N test": int(sp["test"]),
                     "RNA features": int(fs.n_features["rna"]), "Protein features": int(fs.n_features["protein"]),
                     "Methylation features": int(fs.n_features["methy"]),
                     "Protein missing rate": f"{fs.na_rate['protein']:.1%}",
                     "Methylation missing rate": f"{fs.na_rate['methy']:.1%}"})
    SOURCES["Table I"] = "processed_data/gate_<coh>/{sample_split,feature_summary}.tsv"
    return pd.DataFrame(rows)


BLOCK_ROWS = ["mean", "softImpute-concat", "TOBMI-2to1", "PIMMS-DAE", "OmicsNMF-official", "OmiTrans-official",
              "Ridge-1to1", "Ridge-2to1", "MIMIR", NORESID, FINAL]
CELL_ROWS = ["mean", "KNN", "softImpute-concat", "Ridge-2to1", "PIMMS-DAE", "OmicsNMF-official", "MIMIR",
             FINAL + ":AE-only", NORESID, FINAL]


def block_avg(b):
    x = b[(b.mechanism == "block") & (b.modality == b.missing)]
    return x.groupby(["cohort", "method"], as_index=False).agg(m=("z_rmse", "mean"), sd=("z_sd", "mean"))


def table_block(b):
    SOURCES["Table II"] = ("results/ext/seeds3/final_bench_<coh>/ (세 시드 요약), final_c3_<coh>/ eval_summary.tsv; "
                           "OmicsNMF·OmiTrans (BRCA 외): results/ext/seeds3/final_official_<coh>/")
    return _wide(block_avg(b), BLOCK_ROWS)


def cell_avg(b, rate=0.3):
    x = b[(b.missing == "cell") & (b.modality == "avg") & np.isclose(b.rate, rate)]
    return x.rename(columns={"z_rmse": "m", "z_sd": "sd"})


def table_cell30(b):
    x = cell_avg(b)
    parts = []
    for mech in ("mcar", "mnar", "lod"):
        t = _wide(x[x.mechanism == mech], CELL_ROWS)
        t.insert(0, "Mechanism", [MECH_LABEL[mech]] + [""] * (len(t) - 1))
        parts.append(t)
    SOURCES["Table III"] = ("results/ext/seeds3/final_bench_<coh>/, final_c3_<coh>/ (MCAR, rank-based MNAR); "
                            "results/ext/seeds3/final_lod_<coh>/ (detection-limit)")
    return pd.concat(parts, ignore_index=True)


def load_ladder():
    return pd.concat([_read(CUR / "lr_stage5c" / "cell_rate.tsv"), _read(EXT / "lr_stage5c" / "cell_rate.tsv")],
                     ignore_index=True)


def table_ladder(cr):
    w = cr.pivot_table(index=["cohort", "seed", "rate"], columns="stage", values="cell_avg")
    d1 = (w["c1"] - w["c0"]).groupby(["cohort", "rate"]).mean()
    d2 = (w["c2"] - w["c1"]).groupby(["cohort", "rate"]).mean()
    rows = []
    for lab, d in (("Δ(c1 − c0): + cell attention", d1), ("Δ(c2 − c1): + content tokens", d2)):
        for i, r in enumerate([0.1, 0.3, 0.5, 0.7, 0.9]):
            row = {"Comparison": lab if i == 0 else "", "Missing rate": f"{r:.1f}"}
            for c in COHS:
                row[U[c]] = sgn(d.get((c, r), np.nan))
            rows.append(row)
    SOURCES["Table IV"] = "results/{current,ext}/lr_stage5c/cell_rate.tsv"
    return pd.DataFrame(rows), d1, d2


ARMS = ["ctl_base", "w0", "nmf0", "lw0_nmf0", "none", "resid", "resid_nmf0"]


def load_ctl():
    frames = []
    for c in COHS:
        for p, tag in ((root(c) / f"final_ctl_{c}", "ctl"), (EXT / f"final_ctl_lod_{c}", "ctl_lod")):
            d = _read(p / "eval_summary.tsv")
            if d is not None:
                d["cohort"] = c
                frames.append(d)
    return pd.concat(frames, ignore_index=True)


def table_ablation(ctl):
    ctl = ctl[ctl.method.isin(ARMS)]
    blk = ctl[(ctl.mechanism == "block") & (ctl.modality == ctl.missing)].groupby(["cohort", "method"]).z_rmse.mean()
    conds = [("Block average", blk)]
    for mech, lab in (("mnar", "Rank-based MNAR 30%"), ("lod", "Detection-limit MNAR 30%")):
        x = ctl[(ctl.mechanism == mech) & (ctl.modality == "avg") & np.isclose(ctl.rate, 0.3)]
        conds.append((lab, x.groupby(["cohort", "method"]).z_rmse.mean()))
    rows = []
    for lab, s in conds:
        for i, arm in enumerate(ARMS):
            row = {"Condition": lab if i == 0 else "", "Arm": arm}
            for c in COHS:
                v = s.get((c, arm), np.nan)
                row[U[c]] = fmt(v) if np.isfinite(v) else "–"
            rows.append(row)
    SOURCES["Table V"] = "final_ctl_<coh>/eval_summary.tsv; results/ext/final_ctl_lod_<coh>/ (detection-limit)"
    return pd.DataFrame(rows)


def load_wcorr():
    fs = [_read(EXT / "final_wcorr" / f"{c}.tsv") for c in COHS]
    return pd.concat([f for f in fs if f is not None], ignore_index=True)


def table_wcorr(w, method=None, split="test"):
    method = method or FINAL
    x = w[(w.method == method) & (w.split == split)]
    g = x.groupby(["cohort", "modality"]).wcorr.agg(["mean", "std"])
    avg = x.groupby(["cohort", "seed"]).wcorr.mean().groupby("cohort").agg(["mean", "std"])
    rows = []
    for c in COHS:
        row = {"Cohort": U[c]}
        for m in MODS:
            row[MOD_LABEL[m]] = fmt(g.loc[(c, m), "mean"], g.loc[(c, m), "std"])
        row["Average"] = fmt(avg.loc[c, "mean"], avg.loc[c, "std"])
        rows.append(row)
    SOURCES["Table VI"] = "results/ext/final_wcorr/<coh>.tsv (eval_wcorr.py)"
    return pd.DataFrame(rows)


def _seedmean(d, keys, val):
    d = d.copy()
    d["base"] = d["method"].str.replace(r"-s\d$", "", regex=True)
    return d.groupby(keys + ["base"])[val].mean().reset_index().rename(columns={"base": "method"})


BIO_ROWS = ["Ridge-2to1", "MIMIR", "MOCHI-noNMF", NORESID, FINAL]


def table_biology():
    frames = []
    for c in COHS:
        d = _read(root(c) / f"final_amp_{c}" / "amplitude.tsv")
        d["cohort"] = c
        frames.append(d)
    a = pd.concat(frames, ignore_index=True)
    rows = []
    for col, lab in (("pathway_r", "Pathway score correlation (Spearman)"), ("pathway_sd_ratio", "Pathway score SD ratio"),
                     ("ari_mean", "Cluster agreement (mean ARI, k = 2–5)")):
        g = _seedmean(a, ["cohort"], col)
        for i, m in enumerate(BIO_ROWS):
            row = {"Metric": lab if i == 0 else "", "Method": LABEL[m]}
            for c in COHS:
                s = g[(g.cohort == c) & (g.method == m)]
                row[U[c]] = fmt(s[col].iloc[0]) if len(s) else "–"
            rows.append(row)
    SOURCES["Table VII"] = "final_amp_<coh>/amplitude.tsv"
    return pd.DataFrame(rows), a


TASK_LABEL = {"ER": "ER status", "HER2": "HER2 status", "Basal": "Basal-like", "LumAB": "Luminal A/B", "Stage": "Stage III+"}
CLIN_COLS = [("oracle", "Oracle"), ("mean", "Mean"), ("Ridge-2to1", "Ridge 2→1"), ("MIMIR", "MIMIR"), (FINAL, "MOCHI")]


def table_clinical():
    rows = []
    first = True
    for c in COHS:
        d = _read(root(c) / f"final_down_{c}" / "downstream_auc.tsv")
        if d is None or d.empty:
            rows.append({"Measure": "AUROC" if first else "", "Cohort": U[c], "Task": "no stage variable",
                         **{lab: "–" for _, lab in CLIN_COLS}})
            first = False
            continue
        d = d[d.imputed == "rna"]
        g = _seedmean(d, ["task"], "auc")
        npos = d.groupby("task")[["n_eval", "n_pos"]].max()
        for t in [k for k in TASK_LABEL if k in set(g.task)]:
            row = {"Measure": "AUROC" if first else "", "Cohort": U[c],
                   "Task": f"{TASK_LABEL[t]} ({int(npos.n_pos[t])}/{int(npos.n_eval[t])})"}
            first = False
            for key, lab in CLIN_COLS:
                s = g[(g.task == t) & (g.method == key)]
                row[lab] = fmt(s.auc.iloc[0]) if len(s) else "–"
            rows.append(row)
    first = True
    for c in COHS:
        d = _read(root(c) / f"final_surv_{c}" / "survival.tsv")
        d = d[d.eval_set == "heldout"]
        obs = d[(d.missing == "complete") & (d.method == "observed")]
        x = d[d.missing == "missing-rna"]
        g = _seedmean(x, [], "c_index")
        row = {"Measure": "C-index" if first else "", "Cohort": U[c],
               "Task": f"Overall survival ({int(obs.n_events.iloc[0])} events)", "Oracle": fmt(obs.c_index.iloc[0])}
        first = False
        for key, lab in CLIN_COLS[1:]:
            s = g[g.method == key]
            row[lab] = fmt(s.c_index.iloc[0]) if len(s) else "–"
        rows.append(row)
    SOURCES["Table VIII"] = "final_down_<coh>/downstream_auc.tsv (imputed = rna); final_surv_<coh>/survival.tsv (heldout, missing-rna)"
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 보충 표 (새 실험)
def supp_lod_by_layer(b):
    x = b[(b.mechanism == "lod") & b.method.isin(CELL_ROWS + ["Ridge-1to1", "OmicsNMF-official", "OmiTrans-official"])]
    x = x.assign(cell=[fmt(m, s) for m, s in zip(x.z_rmse, x.z_sd)], Cohort=x.cohort.map(U),
                 Modality=x.modality.map(MOD_LABEL), Method=x.method.map(lambda k: LABEL.get(k, k)))
    t = x.pivot_table(index=["Cohort", "rate", "Modality"], columns="Method", values="cell", aggfunc="first")
    order = [LABEL.get(k, k) for k in ["mean", "KNN", "softImpute-concat", "Ridge-1to1", "Ridge-2to1", "PIMMS-DAE",
                                        "OmicsNMF-official", "OmiTrans-official", "MIMIR", FINAL + ":AE-only", NORESID, FINAL]]
    t = t[[c for c in order if c in t.columns]].reset_index().rename(columns={"rate": "Missing rate"})
    t["Cohort"] = pd.Categorical(t.Cohort, [U[c] for c in COHS], ordered=True)
    t["Modality"] = pd.Categorical(t.Modality, ["Protein", "RNA", "Methylation", "Average"], ordered=True)
    return t.sort_values(["Cohort", "Missing rate", "Modality"]).reset_index(drop=True)


def supp_wcorr(w):
    g = w.groupby(["cohort", "method", "split", "modality"]).wcorr.agg(["mean", "std"]).reset_index()
    g["cell"] = [fmt(m, s) for m, s in zip(g["mean"], g["std"])]
    g["col"] = g.split + " " + g.modality.map(MOD_LABEL)
    t = g.pivot_table(index=["cohort", "method"], columns="col", values="cell", aggfunc="first").reset_index()
    t["Method"] = t.method.map(LABEL)
    t["Cohort"] = pd.Categorical(t.cohort.map(U), [U[c] for c in COHS], ordered=True)
    cols = ["Cohort", "Method"] + [f"{s} {MOD_LABEL[m]}" for s in ("train", "test") for m in MODS]
    return t.sort_values(["Cohort", "Method"])[cols].reset_index(drop=True)


def supp_official(b):
    x = b[b.method.isin(["OmicsNMF-official", "OmiTrans-official", "Ridge-1to1"]) & (b.mechanism == "block")
          & (b.modality == b.missing)]
    t = x.pivot_table(index=["cohort", "method"], columns="missing", values="z_rmse").reset_index()
    t["Average"] = t[MODS].mean(1)
    t = t[t.cohort.isin(set(b[b.method == "OmicsNMF-official"].cohort))]
    t["Cohort"] = pd.Categorical(t.cohort.map(U), [U[c] for c in COHS], ordered=True)
    t["Method"] = t.method.map(LABEL)
    t = t.rename(columns={m: MOD_LABEL[m] for m in MODS})
    return t.sort_values(["Cohort", "Method"])[["Cohort", "Method", "Protein", "RNA", "Methylation", "Average"]].round(3).reset_index(drop=True)


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    b = load_bench()
    print(table_cohorts().to_string(index=False))
    print(table_block(b).to_string(index=False))
    print(table_cell30(b).to_string(index=False))
    print(table_ladder(load_ladder())[0].to_string(index=False))
    try:
        print(table_ablation(load_ctl()).to_string(index=False))
    except Exception as e:  # noqa
        print("ablation:", e)
    print(table_wcorr(load_wcorr()).to_string(index=False))
    print(table_biology()[0].to_string(index=False))
    print(table_clinical().to_string(index=False))
