#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""최종 결과 tsv 들을 한 권의 엑셀과 마크다운 표로 모은다.

입력 (results/current/ 아래):
  final_bench_<coh>/eval_summary.tsv   블록·MCAR·MNAR 벤치마크 (test, 3 모델시드 × 3 마스크시드)
  final_nsweep_<coh>/eval_summary.tsv  학습 환자 수 곡선 (test)
  final_ctl_<coh>/eval_summary.tsv     NMF 채널 7-arm 제거실험 (test, 블록)
  lr_stage5c/cell_rate.tsv             칸 사다리 c0/c1/c2 × 결측률 (test)
  lr_ctl/<arm>/amp_<coh>_s<k>/amplitude.tsv   7-arm 경로 진폭 (MOCHI 행만 사용)
  final_amp_<coh>/amplitude.tsv        최종 모형 vs 비교군 경로 진폭
  final_bio_<coh>/biology.tsv          생물학 보존 (경로 상관, DE, RNA-단백질, 메틸-발현)
  final_down_<coh>/downstream_auc.tsv  하위과제 AUROC
  final_surv_<coh>/survival.tsv        생존 C-index
출력:
  paper/final/MOCHI_results_tables.xlsx
  paper/final/tables_md/<표이름>.md   (문서 빌드에서 {{표이름}} 으로 삽입)
  paper/final/figures/*.png
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "current"
OUT = ROOT / "paper" / "final"
MD = OUT / "tables_md"
FIG = OUT / "figures"
MD.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

COHS = ["brca", "luad", "kirc"]
COH_LABEL = {"brca": "BRCA", "luad": "LUAD", "kirc": "KIRC"}
MODS = ["protein", "rna", "methyl"]
MOD_LABEL = {"protein": "Protein (RPPA)", "rna": "RNA", "methyl": "Methylation", "avg": "Average"}

# 보고 이름 (내부 이름 → 논문 이름)
METHOD_LABEL = {
    "mean": "Mean", "KNN": "KNN", "softImpute": "softImpute", "softImpute-concat": "softImpute-concat",
    "Ridge-1to1": "Ridge 1→1", "Ridge-2to1": "Ridge 2→1", "TOBMI-2to1": "TOBMI", "TOBMI-1to1": "TOBMI 1→1",
    "observed": "Observed (true data)", "oracle": "Oracle (true block)",
    "PIMMS-DAE": "PIMMS-DAE", "OmicsNMF-official": "OmicsNMF", "OmiTrans-official": "OmiTrans",
    "MIMIR": "MIMIR", "MOCHI": "MOCHI (full)", "MOCHI-noTok": "MOCHI w/o content tokens",
    "MOCHI-meanCell": "MOCHI w/o cell attention", "MOCHI-noNMF": "MOCHI w/o NMF prior",
    "MOCHI-ctlBase": "MOCHI block-only anchor", "MOCHI:AE-only": "MOCHI AE-only (no fusion)",
    "MOCHI-resid": "MOCHI + NMF residual",
    "ctl_base": "ctl_base (λw=2, λnmf=0.1, tokens)", "w0": "w0 (λw=0)", "nmf0": "nmf0 (λnmf=0)",
    "lw0_nmf0": "lw0_nmf0 (λw=0, λnmf=0)", "none": "none (no tokens, no losses)",
    "resid": "resid (+γWH residual)", "resid_nmf0": "resid_nmf0 (+γWH, λnmf=0)",
}
MAIN_ORDER = ["mean", "KNN", "softImpute", "softImpute-concat", "Ridge-1to1", "Ridge-2to1", "TOBMI-2to1",
              "PIMMS-DAE", "OmicsNMF-official", "OmiTrans-official", "MIMIR",
              "MOCHI-ctlBase", "MOCHI-noNMF", "MOCHI-meanCell", "MOCHI-noTok", "MOCHI", "MOCHI-resid", "MOCHI:AE-only"]
CTL_ORDER = ["ctl_base", "w0", "nmf0", "lw0_nmf0", "none", "resid", "resid_nmf0"]

sheets = {}   # 시트명 → DataFrame
notes = {}    # 시트명 → 설명


def read(p):
    p = Path(p)
    if not p.exists():
        print(f"  [없음] {p.relative_to(ROOT)}")
        return None
    df = pd.read_csv(p, sep="\t")
    # eval_final_bench 는 Ridge/TOBMI 를 method="Ridge", setting="1to1"/"2to1" 로 쓴다 → 한 이름으로 합친다
    if {"method", "setting"} <= set(df.columns):
        two = df["method"].isin(["Ridge", "TOBMI"])
        df.loc[two, "method"] = df.loc[two, "method"] + "-" + df.loc[two, "setting"]
    return df


def fmt(m, s=None, d=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return ""
    if s is None or (isinstance(s, float) and np.isnan(s)) or s == 0:
        return f"{m:.{d}f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


def order_methods(ms, order):
    rank = {m: i for i, m in enumerate(order)}
    return sorted(ms, key=lambda m: (rank.get(m, 999), m))


def to_md(df, name, title=None, floatfmt=".3f"):
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
        elif df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
    df = df.fillna("")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    text = ("**" + title + "**\n\n" if title else "") + "\n".join(lines) + "\n"
    (MD / f"{name}.md").write_text(text, encoding="utf-8")
    return text


def add(name, df, note, md_title=None):
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    sheets[name] = df
    notes[name] = note
    to_md(df, name, md_title)
    print(f"  시트 {name}: {df.shape}")


# ---------------------------------------------------------------- 벤치마크
def load_bench():
    frames = []
    for c in COHS:
        d = read(RES / f"final_bench_{c}" / "eval_summary.tsv")
        if d is not None:
            d["cohort"] = COH_LABEL[c]
            frames.append(d)
            # c3 (+NMF 저랭크 잔차) 후보는 따로 평가했다. MOCHI-resid 행만 합친다.
            e = read(RES / f"final_c3_{c}" / "eval_summary.tsv")
            if e is not None:
                e = e[e.method.isin(["MOCHI-resid", "MOCHI-resid:AE-only"])].copy()
                e["cohort"] = COH_LABEL[c]
                frames.append(e)
    if not frames:
        return None
    b = pd.concat(frames, ignore_index=True)
    # 변형별 AE-only 행은 융합 기여 표(T5)에서만 쓰므로 주 표에서는 MOCHI 의 것만 남긴다
    drop = b.method.str.endswith(":AE-only") & (b.method != "MOCHI:AE-only")
    return b[~drop].reset_index(drop=True)


bench = load_bench()
if bench is not None:
    bench["z_sd"] = bench[["z_mask_sd", "z_model_sd"]].fillna(0).pow(2).sum(1).pow(0.5)

    # T1 블록 번역: cohort × target 행, method 열
    b = bench[(bench.mechanism == "block") & (bench.modality == bench.missing)].copy()
    avg = (b.groupby(["cohort", "method"], as_index=False)
             .agg(z_rmse=("z_rmse", "mean"), z_sd=("z_sd", "mean"), n_model=("n_model", "max")))
    avg["missing"] = "avg"
    b = pd.concat([b, avg], ignore_index=True)
    b["cell"] = [fmt(m, s if n > 1 else None) for m, s, n in zip(b.z_rmse, b.z_sd, b.n_model)]
    t1 = b.pivot_table(index=["cohort", "missing"], columns="method", values="cell", aggfunc="first")
    t1 = t1[order_methods(t1.columns, MAIN_ORDER)]
    t1 = t1.reindex([(COH_LABEL[c], m) for c in COHS for m in MODS + ["avg"]])
    t1 = t1.rename(columns=METHOD_LABEL).reset_index()
    t1["missing"] = t1["missing"].map(MOD_LABEL)
    t1 = t1.rename(columns={"cohort": "Cohort", "missing": "Missing block"})
    add("T1_block_zRMSE", t1,
        "Block (whole-omics) missingness, test split. z-RMSE on the held-out block (1.0 = mean imputation). "
        "mean ± SD over 3 training seeds for MOCHI variants; single run for baselines. Lower is better.",
        "Table 1. Block-missing translation error (z-RMSE, test).")

    t1n = b.pivot_table(index=["cohort", "missing"], columns="method", values="z_rmse")
    t1n = t1n[order_methods(t1n.columns, MAIN_ORDER)].rename(columns=METHOD_LABEL).reset_index()
    sheets["T1_block_numeric"] = t1n
    notes["T1_block_numeric"] = "Numeric version of T1 (mean z-RMSE)."

    # T2 칸 결측 30%
    c = bench[(bench.mechanism.isin(["mcar", "mnar"])) & (np.isclose(bench.rate, 0.3))].copy()
    c["cell"] = [fmt(m, s if n > 1 else None) for m, s, n in zip(c.z_rmse, c.z_sd, c.n_model)]
    t2 = c.pivot_table(index=["cohort", "mechanism", "modality"], columns="method", values="cell", aggfunc="first")
    t2 = t2[order_methods(t2.columns, MAIN_ORDER)]
    t2 = t2.reindex([(COH_LABEL[k], mech, m) for k in COHS for mech in ["mcar", "mnar"] for m in MODS + ["avg"]])
    t2 = t2.rename(columns=METHOD_LABEL).reset_index()
    t2["mechanism"] = t2["mechanism"].str.upper()
    t2["modality"] = t2["modality"].map(MOD_LABEL)
    t2 = t2.rename(columns={"cohort": "Cohort", "mechanism": "Mechanism", "modality": "Modality"})
    add("T2_cell30_zRMSE", t2,
        "Cell-wise missingness at 30% rate (MCAR and MNAR), test split. z-RMSE on masked cells; "
        "mean ± SD over 3 mask seeds × 3 training seeds (sqrt of summed variances).",
        "Table 2. Cell-wise imputation error at 30% missingness (z-RMSE, test).")

    # T3 결측률 곡선 (avg modality)
    r = bench[(bench.mechanism.isin(["mcar", "mnar"])) & (bench.modality == "avg")].copy()
    r["cell"] = [fmt(m, s if n > 1 else None) for m, s, n in zip(r.z_rmse, r.z_sd, r.n_model)]
    t3 = r.pivot_table(index=["cohort", "mechanism", "rate"], columns="method", values="cell", aggfunc="first")
    t3 = t3[order_methods(t3.columns, MAIN_ORDER)].rename(columns=METHOD_LABEL).reset_index()
    t3["mechanism"] = t3["mechanism"].str.upper()
    t3 = t3.rename(columns={"cohort": "Cohort", "mechanism": "Mechanism", "rate": "Missing rate"})
    add("T3_cell_rate_curve", t3,
        "Cell-wise imputation error (average of three modalities) as a function of missing rate 0.1–0.9, test split.",
        "Table 3. Cell-wise error across missing rates (z-RMSE averaged over modalities, test).")

    # T4 원척도 지표
    keep = ["mean", "Ridge-2to1", "TOBMI-2to1", "OmicsNMF-official", "OmiTrans-official", "PIMMS-DAE", "MIMIR", "MOCHI", "MOCHI-resid"]
    raw = bench[(bench.mechanism == "block") & (bench.modality == bench.missing) & bench.method.isin(keep)]
    t4 = raw[["cohort", "missing", "method", "z_rmse", "rmse", "mae", "r2", "n_cells"]].copy()
    t4["method"] = t4["method"].map(METHOD_LABEL)
    t4["missing"] = t4["missing"].map(MOD_LABEL)
    t4 = t4.rename(columns={"cohort": "Cohort", "missing": "Missing block", "method": "Method",
                            "z_rmse": "z-RMSE", "rmse": "RMSE (raw)", "mae": "MAE (raw)", "r2": "R²", "n_cells": "n cells"})
    add("T4_block_raw_metrics", t4,
        "Block-missing translation on the original (un-standardised) scale: RMSE, MAE and R² on the held-out block, "
        "plus z-RMSE. Mean over training seeds.",
        "Table S1. Block translation on the raw scale.")

    # 융합 기여 (MOCHI vs AE-only)
    f = bench[(bench.mechanism.isin(["mcar", "mnar"])) & (bench.modality == "avg")
              & bench.method.isin(["MOCHI", "MOCHI:AE-only", "MIMIR", "MOCHI-resid"])]
    t5 = f.pivot_table(index=["cohort", "mechanism", "rate"], columns="method", values="z_rmse").reset_index()
    if {"MOCHI", "MOCHI:AE-only"} <= set(t5.columns):
        t5["Δ fusion (MOCHI − AE-only)"] = t5["MOCHI"] - t5["MOCHI:AE-only"]
    if {"MOCHI", "MIMIR"} <= set(t5.columns):
        t5["Δ vs MIMIR (MOCHI − MIMIR)"] = t5["MOCHI"] - t5["MIMIR"]
    t5 = t5.rename(columns=METHOD_LABEL).rename(columns={"cohort": "Cohort", "mechanism": "Mechanism", "rate": "Missing rate"})
    t5["Mechanism"] = t5["Mechanism"].str.upper()
    add("T5_fusion_contribution", t5,
        "Contribution of cross-omics fusion in the cell-wise regime: MOCHI (fusion) vs the same model's own-omics "
        "autoencoder path only (AE-only), and vs MIMIR. Negative Δ favours MOCHI.",
        "Table S2. Fusion contribution in the cell-wise regime (z-RMSE, test).")

# ---------------------------------------------------------------- 칸 사다리 (cell_rate.tsv)
cr = read(RES / "lr_stage5c" / "cell_rate.tsv")
if cr is not None:
    g = cr.groupby(["cohort", "stage", "rate"])["cell_avg"].agg(["mean", "std"]).reset_index()
    g["cell"] = [fmt(m, s, 4) for m, s in zip(g["mean"], g["std"])]
    t = g.pivot_table(index=["cohort", "rate"], columns="stage", values="cell", aggfunc="first").reset_index()
    # 짝지은 차이
    w = cr.pivot_table(index=["cohort", "rate", "seed"], columns="stage", values="cell_avg")
    for a, bname, col in [("c1", "c0", "Δ(c1−c0)"), ("c2", "c1", "Δ(c2−c1)"), ("c2", "c0", "Δ(c2−c0)")]:
        d = (w[a] - w[bname]).groupby(level=[0, 1]).agg(["mean", "std", lambda x: int((x < 0).sum())])
        d.columns = ["m", "s", "neg"]
        t[col] = [f"{m:+.4f} ± {s:.4f} ({n}/3)" for m, s, n in zip(d["m"].values, d["s"].values, d["neg"].values)]
    t["cohort"] = t["cohort"].map(COH_LABEL)
    t = t.rename(columns={"cohort": "Cohort", "rate": "Missing rate",
                          "c0": "c0: mean fusion, no tokens", "c1": "c1: + cell attention", "c2": "c2: + content tokens"})
    add("T6_cell_ladder", t,
        "Cell-path ladder (paired over 3 training seeds), test split, MCAR masks, average of three modalities. "
        "Δ columns: mean ± SD of the per-seed difference and the number of seeds (out of 3) where the later stage is better.",
        "Table 4. Cell-path ablation ladder (z-RMSE, test).")

# ---------------------------------------------------------------- NMF 7-arm 제거실험
def load_ctl():
    frames = []
    for c in COHS:
        d = read(RES / f"final_ctl_{c}" / "eval_summary.tsv")
        if d is not None:
            d["cohort"] = COH_LABEL[c]
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else None


ctl = load_ctl()
if ctl is not None:
    ctl["z_sd"] = ctl[["z_mask_sd", "z_model_sd"]].fillna(0).pow(2).sum(1).pow(0.5)
    b = ctl[(ctl.mechanism == "block") & (ctl.modality == ctl.missing) & ctl.method.isin(CTL_ORDER)].copy()
    avg = b.groupby(["cohort", "method"], as_index=False).agg(z_rmse=("z_rmse", "mean"), z_sd=("z_sd", "mean"), n_model=("n_model", "max"))
    avg["missing"] = "avg"
    b = pd.concat([b, avg], ignore_index=True)
    b["cell"] = [fmt(m, s if n > 1 else None) for m, s, n in zip(b.z_rmse, b.z_sd, b.n_model)]
    t = b.pivot_table(index=["cohort", "missing"], columns="method", values="cell", aggfunc="first")
    t = t[order_methods(t.columns, CTL_ORDER)]
    t = t.reindex([(COH_LABEL[c], m) for c in COHS for m in MODS + ["avg"]]).reset_index()
    t["missing"] = t["missing"].map(MOD_LABEL)
    t = t.rename(columns={"cohort": "Cohort", "missing": "Missing block"})
    add("T7_nmf_ablation_block", t,
        "NMF-channel ablation (7 arms, block path, all GAN off, λ_loo=1.5, λ_con=0.2), block-missing z-RMSE on test, "
        "mean ± SD over 3 training seeds. ctl_base = anchor with W-head loss, output NMF regulariser and tokens; "
        "none = all NMF channels removed; resid arms add the low-rank γWH residual to the decoder.",
        "Table 5. NMF-channel ablation, block-missing error (z-RMSE, test).")
    cc = ctl[(ctl.mechanism.isin(["mcar", "mnar"])) & (ctl.modality == "avg") & ctl.method.isin(CTL_ORDER)].copy()
    cc["cell"] = [fmt(m, s if n > 1 else None) for m, s, n in zip(cc.z_rmse, cc.z_sd, cc.n_model)]
    t = cc.pivot_table(index=["cohort", "mechanism"], columns="method", values="cell", aggfunc="first")
    t = t[order_methods(t.columns, CTL_ORDER)].reset_index()
    t["mechanism"] = t["mechanism"].str.upper()
    t = t.rename(columns={"cohort": "Cohort", "mechanism": "Mechanism"})
    add("T7b_nmf_ablation_cell30", t,
        "Same 7 arms, cell-wise 30% missingness (average over modalities). Note these arms were trained without λ_cell "
        "(block-only objective), so cell-wise numbers reflect the untrained cell path.",
        "Table S3. NMF-channel ablation, cell-wise 30% error (z-RMSE, test).")

# 7-arm 경로 진폭 (MOCHI 행만; MIMIR 행은 누수 모형이라 버린다)
rows = []
for arm in CTL_ORDER:
    for c in COHS:
        for s in range(3):
            p = RES / "lr_ctl" / arm / f"amp_{c}_s{s}" / "amplitude.tsv"
            if p.exists():
                d = pd.read_csv(p, sep="\t")
                d = d[d.method == "MOCHI"].copy()
                d["arm"], d["cohort"], d["seed"] = arm, COH_LABEL[c], s
                rows.append(d)
if rows:
    amp7 = pd.concat(rows, ignore_index=True)
    cols = [k for k in ["pathway_r", "pathway_sd_ratio", "ari_mean", "centroid_acc_mean", "gene_recall",
                        "gene_effect_ratio", "pathway_recall", "pathway_effect_ratio"] if k in amp7.columns]
    g = amp7.groupby(["cohort", "arm"])[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=g.index)
    for k in cols:
        out[k] = [fmt(m, s) for m, s in zip(g[(k, "mean")], g[(k, "std")])]
    out["n_seeds"] = amp7.groupby(["cohort", "arm"]).size()
    out = out.reset_index()
    out["arm"] = pd.Categorical(out["arm"], CTL_ORDER, ordered=True)
    out = out.sort_values(["cohort", "arm"]).rename(columns={"cohort": "Cohort", "arm": "Arm"})
    add("T8_nmf_ablation_biology", out,
        "Biology preservation of the imputed RNA block for the 7 NMF-channel arms (test, mean ± SD over seeds). "
        "pathway_r: Spearman correlation of Hallmark pathway scores (true vs imputed); pathway_sd_ratio: amplitude ratio "
        "(1 = preserved); ari_mean: k-means cluster agreement (k=2..5) between true and imputed RNA; recall/effect_ratio: "
        "ER+/− differential-expression recovery (BRCA only).",
        "Table S4. NMF-channel ablation, biology preservation of imputed RNA.")

# ---------------------------------------------------------------- nsweep
def load_nsweep():
    frames = []
    for c in COHS:
        d = read(RES / f"final_nsweep_{c}" / "eval_summary.tsv")
        if d is not None:
            d["cohort"] = COH_LABEL[c]
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else None


ns = load_nsweep()
if ns is not None:
    b = ns[(ns.mechanism == "block") & (ns.modality == ns.missing) & ns.method.isin(["n100", "n200", "n300", "full"])].copy()
    avg = b.groupby(["cohort", "method"], as_index=False).agg(z_rmse=("z_rmse", "mean"), z_model_sd=("z_model_sd", "mean"), n_model=("n_model", "max"))
    avg["missing"] = "avg"
    b = pd.concat([b, avg], ignore_index=True)
    ntr = {"BRCA": 441, "LUAD": 223, "KIRC": 203}
    b["n_train"] = [ntr[c] if m == "full" else int(m[1:]) for c, m in zip(b.cohort, b.method)]
    b["cell"] = [fmt(m, s if n > 1 else None) for m, s, n in zip(b.z_rmse, b.z_model_sd, b.n_model)]
    t = b.pivot_table(index=["cohort", "n_train"], columns="missing", values="cell", aggfunc="first")
    t = t[[m for m in MODS + ["avg"] if m in t.columns]].rename(columns=MOD_LABEL).reset_index()
    t = t.rename(columns={"cohort": "Cohort", "n_train": "Training patients"})
    add("T9_nsweep", t,
        "Learning curve: MOCHI (block-path configuration) trained on random subsets of the training patients "
        "(subset fixed across seeds), block-missing z-RMSE on the full test split, mean ± SD over 3 seeds.",
        "Table 6. Effect of training-set size on block translation (z-RMSE, test).")

# ---------------------------------------------------------------- 생물학 (final_amp / final_bio)
def seedmean(df, keycols, name_col="method"):
    """MOCHI-s0/s1/s2 처럼 시드가 이름에 붙은 행을 평균한다."""
    df = df.copy()
    df["base"] = df[name_col].str.replace(r"-s\d$", "", regex=True)
    num = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in keycols]
    g = df.groupby(keycols + ["base"])[num].agg(["mean", "std"])
    out = pd.DataFrame(index=g.index)
    for k in num:
        out[k] = [fmt(m, s) for m, s in zip(g[(k, "mean")], g[(k, "std")])]
    return out.reset_index().rename(columns={"base": name_col})


BIO_ORDER = ["mean", "Ridge-2to1", "MIMIR", "MOCHI-noNMF", "MOCHI-noTok", "MOCHI", "MOCHI-resid"]
frames = []
for c in COHS:
    d = read(RES / f"final_amp_{c}" / "amplitude.tsv")
    if d is not None:
        d.insert(0, "cohort", COH_LABEL[c])
        frames.append(d)
if frames:
    amp = pd.concat(frames, ignore_index=True)
    cols = [k for k in ["pathway_r", "pathway_sd_ratio", "ari_mean", "centroid_acc_mean", "gene_recall",
                        "gene_effect_ratio", "gene_d_ratio", "pathway_recall", "pathway_effect_ratio",
                        "er_silhouette", "subtype_silhouette"] if k in amp.columns]
    t = seedmean(amp[["cohort", "method"] + cols], ["cohort"])
    t["method"] = pd.Categorical(t["method"], BIO_ORDER + sorted(set(t["method"]) - set(BIO_ORDER)), ordered=True)
    t = t.sort_values(["cohort", "method"])
    t["method"] = t["method"].astype(str).map(lambda m: METHOD_LABEL.get(m, m))
    t = t.rename(columns={"cohort": "Cohort", "method": "Method"})
    add("T10_biology_amplitude", t,
        "Biology preservation of the imputed RNA block (RNA block missing, predicted from protein + methylation), test. "
        "Hallmark pathway score correlation and amplitude ratio, k-means cluster agreement with the true RNA (ARI, k=2..5), "
        "ER-status differential-expression recovery (BRCA only). MOCHI rows: mean ± SD over 3 seeds.",
        "Table 7. Biological preservation of imputed RNA.")

frames = []
for c in COHS:
    d = read(RES / f"final_bio_{c}" / "biology.tsv")
    if d is not None:
        d.insert(0, "cohort", COH_LABEL[c])
        frames.append(d)
if frames:
    bio = pd.concat(frames, ignore_index=True)
    cols = [k for k in bio.columns if k not in ("cohort", "modality", "method")]
    t = seedmean(bio, ["cohort", "modality"])
    t["method"] = pd.Categorical(t["method"], BIO_ORDER + sorted(set(t["method"]) - set(BIO_ORDER)), ordered=True)
    t = t.sort_values(["cohort", "modality", "method"])
    t["method"] = t["method"].astype(str).map(lambda m: METHOD_LABEL.get(m, m))
    t = t.rename(columns={"cohort": "Cohort", "modality": "Imputed block", "method": "Method"})
    add("T11_biology_full", t,
        "Extended biology-preservation metrics per imputed block: pathway correlation, patient-similarity correlation, "
        "kNN-graph overlap, DE t-statistic correlation and top-100 overlap (RNA); RNA–protein correlation recovery (protein); "
        "methylation–expression anticorrelation recovery (methylation). MOCHI rows: mean ± SD over 3 seeds.",
        "Table S5. Extended biology-preservation metrics.")

# ---------------------------------------------------------------- 하위과제
frames = []
for c in COHS:
    d = read(RES / f"final_down_{c}" / "downstream_auc.tsv")
    if d is not None:
        d.insert(0, "cohort", COH_LABEL[c])
        frames.append(d)
if frames:
    dn = pd.concat(frames, ignore_index=True)
    dn["base"] = dn["method"].str.replace(r"-s\d$", "", regex=True)
    g = dn.groupby(["cohort", "task", "imputed", "base"]).agg(auc=("auc", "mean"), sd=("auc", "std"),
                                                              n=("auc", "size"), lo=("ci_lo", "mean"), hi=("ci_hi", "mean"),
                                                              n_eval=("n_eval", "max"), n_pos=("n_pos", "max")).reset_index()
    g["cell"] = [f"{a:.3f} ± {s:.3f}" if n > 1 else f"{a:.3f} [{lo:.2f}, {hi:.2f}]"
                 for a, s, n, lo, hi in zip(g.auc, g.sd, g.n, g.lo, g.hi)]
    order = ["oracle", "mean", "Ridge-1to1", "Ridge-2to1", "MIMIR", "MOCHI-noNMF", "MOCHI-noTok", "MOCHI", "MOCHI-resid"]
    t = g.pivot_table(index=["cohort", "task", "imputed", "n_eval", "n_pos"], columns="base", values="cell", aggfunc="first")
    t = t[order_methods(t.columns, order)].rename(columns=METHOD_LABEL).reset_index()
    t = t.rename(columns={"cohort": "Cohort", "task": "Task", "imputed": "Imputed block", "n_eval": "n eval", "n_pos": "n positive"})
    add("T12_downstream_AUROC", t,
        "Downstream classification: a logistic-regression classifier is trained on true training data and applied to "
        "val+test patients whose indicated block was imputed by each method. AUROC with 95% bootstrap CI (single-run methods) "
        "or mean ± SD over 3 seeds (MOCHI). oracle = true block. ER/HER2/Basal/LumAB available for BRCA only; Stage (III+ vs I/II) for all.",
        "Table 8. Downstream clinical classification from imputed blocks (AUROC).")

# ---------------------------------------------------------------- 생존
frames = []
for c in COHS:
    d = read(RES / f"final_surv_{c}" / "survival.tsv")
    if d is not None:
        d.insert(0, "cohort", COH_LABEL[c])
        frames.append(d)
if frames:
    sv = pd.concat(frames, ignore_index=True)
    sv["base"] = sv["method"].str.replace(r"-s\d$", "", regex=True)
    g = sv.groupby(["cohort", "eval_set", "missing", "base"]).agg(c=("c_index", "mean"), sd=("c_index", "std"), n=("c_index", "size"),
                                                                    p=("logrank_p", "mean"), n_pat=("n", "max"), ev=("n_events", "max")).reset_index()
    g["cell"] = [f"{a:.3f} ± {s:.3f}" if n > 1 else f"{a:.3f}" for a, s, n in zip(g.c, g.sd, g.n)]
    order = ["observed", "mean", "TOBMI-1to1", "TOBMI-2to1", "Ridge-1to1", "Ridge-2to1", "OmicsNMF-official", "OmiTrans-official", "MIMIR", "MOCHI-noNMF", "MOCHI-noTok", "MOCHI", "MOCHI-resid"]
    t = g.pivot_table(index=["cohort", "eval_set", "missing", "n_pat", "ev"], columns="base", values="cell", aggfunc="first")
    t = t[order_methods(t.columns, order)].rename(columns=METHOD_LABEL).reset_index()
    t = t.rename(columns={"cohort": "Cohort", "eval_set": "Eval set", "missing": "Missing block", "n_pat": "n", "ev": "events"})
    add("T13_survival_Cindex", t,
        "Overall-survival Cox model fitted on 15 PCA components of the true training data (all three blocks), applied to "
        "test patients with one block imputed. Harrell's C-index; observed = true data. MOCHI: mean ± SD over 3 seeds.",
        "Table 9. Survival prognostication from imputed data (C-index).")

# ---------------------------------------------------------------- 검증 집합에서 잔차 확인 (c3 는 test 제거실험 뒤에 추가됐다)
frames = []
for c in COHS:
    d = read(RES / f"final_val_{c}" / "eval_summary.tsv")
    if d is not None:
        d["cohort"] = COH_LABEL[c]
        frames.append(d)
if frames:
    vb = pd.concat(frames, ignore_index=True)
    vb = vb[vb.mechanism.isin(["mcar", "mnar"]) & np.isclose(vb.rate, 0.3)
            & vb.method.isin(["MIMIR", "MOCHI", "MOCHI-resid"])].copy()
    vb["z_sd"] = vb[["z_mask_sd", "z_model_sd"]].fillna(0).pow(2).sum(1).pow(0.5)
    vb["cell"] = [fmt(m, s if n > 1 else None) for m, s, n in zip(vb.z_rmse, vb.z_sd, vb.n_model)]
    t = vb.pivot_table(index=["cohort", "mechanism", "modality"], columns="method", values="cell", aggfunc="first")
    num = vb.pivot_table(index=["cohort", "mechanism", "modality"], columns="method", values="z_rmse")
    t = t.reindex([(COH_LABEL[c], mech, m) for c in COHS for mech in ["mcar", "mnar"] for m in MODS + ["avg"]])
    num = num.reindex(t.index)
    t["Δ residual (vs full)"] = (num["MOCHI-resid"] - num["MOCHI"]).map(lambda v: f"{v:+.3f}")
    t["Δ vs MIMIR"] = (num["MOCHI-resid"] - num["MIMIR"]).map(lambda v: f"{v:+.3f}")
    t = t.rename(columns=METHOD_LABEL).reset_index()
    t["mechanism"] = t["mechanism"].str.upper()
    t["modality"] = t["modality"].map(MOD_LABEL)
    t = t.rename(columns={"cohort": "Cohort", "mechanism": "Mechanism", "modality": "Modality"})
    add("T14_val_residual", t,
        "Validation-split check of the low-rank residual, at 30% cell-wise missingness. The residual was added after "
        "seeing the test ablation, so this split is the confirmation. Early stopping used validation MCAR cell error, "
        "not MNAR. Δ residual = (MOCHI + NMF residual) − MOCHI (full); negative favours the residual.",
        "Table S7. Validation check of the NMF residual (z-RMSE, 30% cell-wise).")

# ---------------------------------------------------------------- MIMIR 누수 보고
leak = pd.DataFrame([
    ["BRCA", "MIMIR (leaked split)", 0.729, 0.697, 0.720, 0.715, 0.638],
    ["BRCA", "MIMIR (corrected)", 0.911, 0.781, 0.798, 0.830, 0.682],
    ["BRCA", "MOCHI-noTok (seed 0)", 0.914, 0.793, 0.797, 0.835, 0.667],
    ["LUAD", "MIMIR (leaked split)", 0.740, 0.710, 0.707, 0.719, np.nan],
    ["LUAD", "MIMIR (corrected)", 0.924, 0.829, 0.791, 0.848, 0.696],
    ["LUAD", "MOCHI-noTok (seed 0)", 0.913, 0.834, 0.787, 0.845, 0.686],
    ["KIRC", "MIMIR (corrected)", 0.950, 0.808, 0.845, 0.868, 0.727],
    ["KIRC", "MOCHI-noTok (seed 0)", 0.930, 0.822, 0.846, 0.866, 0.718],
], columns=["Cohort", "Model", "Block protein", "Block RNA", "Block methyl", "Block avg", "MCAR 30% avg"])
add("S_MIMIR_leak", leak,
    "Audit of the MIMIR baseline. The official MultiOmicDataset sorts sample IDs; passing positional ranges as "
    "train/val indices mixed 61 of 96 BRCA test patients into MIMIR's phase-2 training set. Numbers from the leaked "
    "and corrected wrappers (test z-RMSE). All MIMIR rows elsewhere in this workbook use the corrected wrapper.",
    "Table S6. Effect of the split-leak fix on the MIMIR baseline (z-RMSE, test).")

# ---------------------------------------------------------------- 데이터 요약
data_rows = []
for c, (ntr, nva, nte) in {"brca": (441, 94, 96), "luad": (223, 47, 49), "kirc": (203, 43, 45)}.items():
    fs = read(ROOT / "processed_data" / f"gate_{c}" / "feature_summary.tsv")
    na = {r.modality: r.na_rate for r in fs.itertuples()} if fs is not None else {}
    data_rows.append([COH_LABEL[c], ntr + nva + nte, ntr, nva, nte, 2000, 487, 5000,
                      f"{na.get('protein', np.nan):.1%}", f"{na.get('methy', np.nan):.1%}"])
data = pd.DataFrame(data_rows, columns=["Cohort", "n total", "n train", "n val", "n test", "RNA features",
                                        "Protein features", "Methylation features", "Protein NA rate", "Methylation NA rate"])
add("Data_cohorts", data,
    "TCGA cohorts (UCSC Xena). Patients with all three omics; 70/15/15 split (seed 42). Features: top-variance genes / CpGs "
    "selected on the training split only; all 487 RPPA antibodies kept. NA rate = native missing cells before any masking.",
    "Table 0. Cohorts.")

# ---------------------------------------------------------------- 그림
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if bench is not None:
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey="row")
        show = ["mean", "softImpute-concat", "Ridge-2to1", "PIMMS-DAE", "MIMIR", "MOCHI", "MOCHI-resid"]
        for j, c in enumerate(COHS):
            for i, mech in enumerate(["mcar", "mnar"]):
                ax = axes[i, j]
                sub = bench[(bench.cohort == COH_LABEL[c]) & (bench.mechanism == mech) & (bench.modality == "avg")]
                for m in show:
                    s = sub[sub.method == m].sort_values("rate")
                    if len(s):
                        ax.errorbar(s.rate, s.z_rmse, yerr=s.z_sd, marker="o", ms=3, capsize=2,
                                    label=METHOD_LABEL.get(m, m), lw=2 if m.startswith("MOCHI") else 1)
                ax.set_title(f"{COH_LABEL[c]} – {mech.upper()}")
                ax.set_xlabel("missing rate")
                if j == 0:
                    ax.set_ylabel("z-RMSE (masked cells)")
                ax.grid(alpha=.3)
                ax.set_ylim(0.6, 1.06)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=7, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(FIG / "fig_cell_rate_curves.png", dpi=200)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
        show = ["mean", "Ridge-2to1", "TOBMI-2to1", "OmicsNMF-official", "OmiTrans-official", "PIMMS-DAE", "MIMIR", "MOCHI", "MOCHI-resid"]
        for j, c in enumerate(COHS):
            ax = axes[j]
            sub = bench[(bench.cohort == COH_LABEL[c]) & (bench.mechanism == "block") & (bench.modality == bench.missing)]
            ms = [m for m in show if m in set(sub.method)]
            x = np.arange(len(MODS))
            w = 0.8 / max(1, len(ms))
            palette = dict(zip(show, plt.cm.tab10.colors))
            for k, m in enumerate(ms):
                s = sub[sub.method == m].set_index("missing").reindex(MODS)
                ax.bar(x + k * w, s.z_rmse, w, yerr=s.z_sd.fillna(0), capsize=1.5, color=palette[m],
                       label=METHOD_LABEL.get(m, m))
            ax.set_xticks(x + w * (len(ms) - 1) / 2)
            ax.set_xticklabels([MOD_LABEL[m] for m in MODS], fontsize=8)
            ax.set_title(COH_LABEL[c])
            ax.axhline(1.0, color="k", lw=.6, ls="--")
            ax.set_ylim(0.6, 1.1)
            ax.grid(axis="y", alpha=.3)
        axes[0].set_ylabel("block z-RMSE")
        hl = {}
        for ax in axes:
            for h, l in zip(*ax.get_legend_handles_labels()):
                hl.setdefault(l, h)
        fig.legend(list(hl.values()), list(hl.keys()), loc="lower center", ncol=9, fontsize=7.5, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(FIG / "fig_block_bars.png", dpi=200)
        plt.close(fig)

    if cr is not None:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
        for j, c in enumerate(COHS):
            ax = axes[j]
            sub = cr[cr.cohort == c]
            for st, lab in [("c0", "c0 mean fusion"), ("c1", "c1 + cell attention"), ("c2", "c2 + content tokens")]:
                g = sub[sub.stage == st].groupby("rate")["cell_avg"].agg(["mean", "std"])
                ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=3, capsize=2, label=lab)
            ax.set_title(COH_LABEL[c]); ax.set_xlabel("missing rate"); ax.grid(alpha=.3)
        axes[0].set_ylabel("z-RMSE (cell-wise, avg)"); axes[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "fig_cell_ladder.png", dpi=200); plt.close(fig)

    if ns is not None:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        b = ns[(ns.mechanism == "block") & (ns.modality == ns.missing) & ns.method.isin(["n100", "n200", "n300", "full"])]
        ntr = {"BRCA": 441, "LUAD": 223, "KIRC": 203}
        for c in COHS:
            sub = b[b.cohort == COH_LABEL[c]].groupby("method").agg(z=("z_rmse", "mean"), sd=("z_model_sd", "mean")).reset_index()
            sub["n"] = [ntr[COH_LABEL[c]] if m == "full" else int(m[1:]) for m in sub.method]
            sub = sub.sort_values("n")
            ax.errorbar(sub.n, sub.z, yerr=sub.sd.fillna(0), marker="o", capsize=2, label=COH_LABEL[c])
        ax.set_xlabel("training patients"); ax.set_ylabel("block z-RMSE (test, avg)"); ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(FIG / "fig_nsweep.png", dpi=200); plt.close(fig)
    print("  그림 저장:", sorted(p.name for p in FIG.glob("*.png")))
except Exception as e:  # noqa
    print("  그림 생략:", e)

# ---------------------------------------------------------------- 엑셀 쓰기
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

xlsx = OUT / "MOCHI_results_tables.xlsx"
# 시트 이름은 생성 순서 그대로 두고, 본문 표 번호만 README 에 적는다.
# T1_block_numeric 은 본문 표가 아니라 표 1 의 숫자 사본이다.
MANUSCRIPT = {
    "Data_cohorts": "Table 0",
    "T1_block_zRMSE": "Table 1",
    "T1_block_numeric": "Table 1 (numeric)",
    "T2_cell30_zRMSE": "Table 2",
    "T3_cell_rate_curve": "Table 3",
    "T6_cell_ladder": "Table 4",
    "T7_nmf_ablation_block": "Table 5",
    "T9_nsweep": "Table 6",
    "T10_biology_amplitude": "Table 7",
    "T12_downstream_AUROC": "Table 8",
    "T13_survival_Cindex": "Table 9",
    "T4_block_raw_metrics": "Table S1",
    "T5_fusion_contribution": "Table S2",
    "T7b_nmf_ablation_cell30": "Table S3",
    "T8_nmf_ablation_biology": "Table S4",
    "T11_biology_full": "Table S5",
    "S_MIMIR_leak": "Table S6",
    "T14_val_residual": "Table S7",
}
missing = sorted(set(notes) - set(MANUSCRIPT))
extra = sorted(set(MANUSCRIPT) - set(notes))
if missing or extra:
    raise SystemExit(f"README 매핑 불일치: 시트에만 {missing}, 매핑에만 {extra}")

def _manuscript_order(label):
    body = label.removeprefix("Table ")
    return (body.startswith("S"), int("".join(ch for ch in body if ch.isdigit())), "(" in body)

order = sorted(notes, key=lambda k: _manuscript_order(MANUSCRIPT[k]))
readme = pd.DataFrame(
    [[MANUSCRIPT[k], k, notes[k]] for k in order],
    columns=["Manuscript table", "Sheet", "Description"],
)
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    for name, df in sheets.items():
        df.to_excel(xw, sheet_name=name[:31], index=False, startrow=2)
        ws = xw.sheets[name[:31]]
        ws["A1"] = notes[name]
        ws["A1"].font = Font(italic=True, size=9)
        ws["A1"].alignment = Alignment(wrap_text=False)
    for ws in xw.book.worksheets:
        hdr_row = 1 if ws.title == "README" else 3
        for cell in ws[hdr_row]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="DDEBF7")
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None and c.row >= hdr_row else 0 for c in col)
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(10, width + 2), 60)
        ws.freeze_panes = ws.cell(row=hdr_row + 1, column=1)
print(f"저장: {xlsx.relative_to(ROOT)}  시트 {len(sheets)}개")
