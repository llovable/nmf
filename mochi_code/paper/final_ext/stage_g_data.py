#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""단계 G(비교군 학습 시드 3개, 검출 한계형의 다른 정의, OmicsNMF·OmiTrans 격자 탐색, LGG 등급 과제) 결과를
엑셀 시트와 원고 틀에 넣을 영문 표로 만든다.

읽기와 시드 요약은 build_report_add.py 의 load(), summarise() 를 그대로 쓴다 (EXT_REPORT_ADD.md 와 같은 수치).
결과 파일이 하나라도 없으면 멈춘다.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_report_add as R  # noqa: E402

COHS, FINAL, NORESID = R.COHS, R.FINAL, R.NORESID
MAIN, SEEDED, OFFICIAL, LABEL = R.MAIN, R.SEEDED, R.OFFICIAL, R.LABEL
TUNED = ["OmicsNMF-tuned", "OmiTrans-tuned"]
MAIN_TUNED = [m for m in MAIN if m not in OFFICIAL] + TUNED
RIDGE = ["Ridge-2to1", "Ridge-1to1"]
RATES = [0.1, 0.3, 0.5, 0.7, 0.9]
LODS = ["lod", "lod_global", "lod_train", "lod_soft"]
MECH = {"block": "Block", "mcar": "MCAR", "mnar": "Rank-based MNAR",
        "lod": "Detection limit: feature-wise, evaluation split (main)",
        "lod_global": "Detection limit: layer-wide threshold",
        "lod_train": "Detection limit: feature-wise, training-split threshold",
        "lod_soft": "Detection limit: noisy boundary"}
CONDS = [("block", 1.0, "Block"), ("mcar", 0.3, "MCAR 30%"), ("mnar", 0.3, "Rank-based MNAR 30%"),
         ("lod", 0.3, "Detection-limit MNAR 30%")]
TUNED_CONDS = CONDS + [("lod", 0.5, "Detection-limit MNAR 50%"), ("lod", 0.7, "Detection-limit MNAR 70%")]
DEFAULT_CFG = {"omicsnmf": "onmf_lr5e-5_M0.1", "omitrans": "ot_lr2e-4_lam100"}


@lru_cache(maxsize=1)
def load():
    """(원자료, 모델 시드별 값, 시드 요약). 요약의 mean 은 모델 시드 평균(마스크 시드는 먼저 평균)."""
    R.missing_files.clear()
    d = R.load()
    if R.missing_files:
        raise FileNotFoundError("단계 G 결과 파일 없음: " + ", ".join(sorted(set(R.missing_files))[:5]))
    per_seed, s = R.summarise(d)
    return d, per_seed, s


def rate_label(mech, r):
    return "–" if mech == "block" else f"{r:.0%}"


def pivot(s, mech, rate, methods=None):
    """암종 × 방법, 층 평균 z-RMSE 의 모델 시드 평균."""
    x = s[(s.mechanism == mech) & np.isclose(s.rate, rate) & (s.modality == "avg")]
    if methods is not None:
        x = x[x.method.isin(methods)]
    return x.pivot(index="cohort", columns="method", values="mean").reindex(COHS)


def best(s, mech, rate, methods=MAIN):
    return pivot(s, mech, rate, methods).idxmin(axis=1)


def nbest(s, mech, rate, who, methods=MAIN):
    return int(best(s, mech, rate, methods).isin(who).sum())


def _cell(y):
    if y.empty:
        return "–"
    m, sd, n = y["mean"].iloc[0], y["sd"].iloc[0], int(y["n"].iloc[0])
    return f"{m:.3f}" if not np.isfinite(sd) else f"{m:.3f} ± {sd:.3f}" + ("" if n == 3 else f" (n={n})")


def by_cohort(s, conds, methods, mean_col=False):
    rows = []
    for mech, rate, lab in conds:
        x = s[(s.mechanism == mech) & np.isclose(s.rate, rate) & (s.modality == "avg")]
        for m in methods:
            r = {"Condition": lab, "Method": LABEL[m]}
            vals = []
            for c in COHS:
                y = x[(x.method == m) & (x.cohort == c)]
                r[c.upper()] = _cell(y)
                vals += list(y["mean"])
            if mean_col:
                r["Mean of 8"] = f"{np.mean(vals):.3f}" if len(vals) == len(COHS) else "–"
            rows.append(r)
    return pd.DataFrame(rows)


def seeds_table(s):
    return by_cohort(s, CONDS, SEEDED + [NORESID, FINAL])


def seed_shift(per_seed):
    """시드 0 단일 값과 세 시드 평균의 차이 (층 평균, 모든 암종·기전·결측률)."""
    x = per_seed[per_seed.method.isin(SEEDED) & (per_seed.modality == "avg")]
    key = ["cohort", "method", "mechanism", "rate"]
    s0 = x[x.model_seed == 0].set_index(key).z_rmse
    j = x.groupby(key).z_rmse.agg(["mean", "std", "count"]).join(s0.rename("seed0")).dropna(subset=["seed0"])
    j = j[j["count"] == 3]
    j["shift"] = j["mean"] - j["seed0"]
    g = j.reset_index().groupby("method").agg(
        **{"Conditions": ("shift", "size"), "Mean shift": ("shift", "mean"),
           "Max |shift|": ("shift", lambda v: v.abs().max()),
           "Median seed SD": ("std", "median"), "Max seed SD": ("std", "max")}).reindex(SEEDED).reset_index()
    g["method"] = g.method.map(LABEL)
    return g.rename(columns={"method": "Method"}).round(4)


def winners(s, mechs, methods=MAIN):
    rows = []
    for mech in mechs:
        for r in ([1.0] if mech == "block" else RATES):
            b = best(s, mech, r, methods).dropna()
            cnt = b.map(LABEL).value_counts()
            rows.append({"Mechanism": MECH[mech], "Missing rate": rate_label(mech, r), "Cohorts": len(b),
                         "MOCHI best": int((b == FINAL).sum()),
                         "Best method (cohorts)": ", ".join(f"{k} {v}" for k, v in cnt.items())})
    return pd.DataFrame(rows)


def lod_mean8(s, methods=MAIN):
    rows = []
    for mech in LODS:
        for m in methods:
            r = {"Definition": MECH[mech], "Method": LABEL[m]}
            for rate in RATES:
                p = pivot(s, mech, rate, [m])
                r[f"{rate:.0%}"] = round(float(p[m].mean()), 3) if m in p and p[m].notna().all() else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def lod_gap(s, other="Ridge-2to1"):
    """MOCHI − other (층 평균 z-RMSE). 음수면 MOCHI 가 낮다."""
    rows = []
    for mech in LODS:
        for rate in RATES:
            p = pivot(s, mech, rate, [FINAL, other])
            dlt = (p[FINAL] - p[other]).dropna()
            rows.append({"Definition": MECH[mech], "Missing rate": f"{rate:.0%}", "Cohorts": len(dlt),
                         "Mean difference": round(dlt.mean(), 3), "Min": round(dlt.min(), 3), "Max": round(dlt.max(), 3),
                         "Cohorts with MOCHI lower": int((dlt < 0).sum())})
    return pd.DataFrame(rows)


def masked_fraction(d):
    n = d[(d.method == "mean") & d.mechanism.str.startswith("lod") & (d.modality != "avg")]
    tot = d[(d.method == "mean") & (d.mechanism == "block") & (d.modality != "avg")].groupby(["cohort", "modality"]).n_cells.first()
    n = n.groupby(["mechanism", "rate", "cohort", "modality"]).n_cells.mean().reset_index()
    n["frac"] = [r.n_cells / tot.get((r.cohort, r.modality), np.nan) for r in n.itertuples()]
    t = n.groupby(["mechanism", "rate"]).frac.agg(["min", "mean", "max"]).round(3).reset_index()
    t["mechanism"] = pd.Categorical(t.mechanism, LODS, ordered=True)
    t = t.sort_values(["mechanism", "rate"])
    t["mechanism"] = t.mechanism.map(MECH)
    t["rate"] = t.rate.map(lambda r: f"{r:.0%}")
    t.columns = ["Definition", "Target rate", "Masked fraction (min)", "Masked fraction (mean)", "Masked fraction (max)"]
    return t


def selection():
    se = pd.read_csv(R.EXT / "official_tuned" / "selection.tsv", sep="\t")
    gv = pd.read_csv(R.EXT / "official_grid" / "grid_val.tsv", sep="\t")
    gd = gv[[r.config == DEFAULT_CFG[r.method] for r in gv.itertuples()]].set_index(["cohort", "method", "pair"]).val_z_rmse
    se = se.join(gd.rename("val_default_point"), on=["cohort", "method", "pair"])
    return se


def selection_table():
    se = selection().drop(columns="ckpt")
    se["cohort"] = pd.Categorical(se.cohort, COHS, ordered=True)
    se = se.sort_values(["method", "cohort", "pair"])
    se["cohort"] = se.cohort.astype(str).str.upper()
    se["method"] = se.method.map({"omicsnmf": "OmicsNMF", "omitrans": "OmiTrans"})
    se["pair"] = se.pair.str.replace("_to_", " → ")
    return se.rename(columns={"cohort": "Cohort", "method": "Method", "pair": "Pair", "config": "Selected config",
                              "val_z_rmse": "Validation z-RMSE (selected)", "hp_lr": "Learning rate", "hp_M": "MSE weight M",
                              "hp_lambda_dist": "λ_dist",
                              "val_default_point": "Validation z-RMSE (default point of the grid)"}).round(4)


def tuned_table(s):
    return by_cohort(s, TUNED_CONDS, ["OmicsNMF-official", "OmicsNMF-tuned", "OmiTrans-official", "OmiTrans-tuned",
                                      "Ridge-2to1", "MIMIR", FINAL], mean_col=True)


GRADE_ROWS = {"oracle": "Oracle (measured)", "mean": "Mean", "Ridge-2to1": "Ridge 2→1", "MIMIR": "MIMIR",
              "MOCHI-resid": "MOCHI", "MOCHI": "MOCHI w/o NMF residual",
              "MOCHI-noTok": "MOCHI w/o content tokens", "MOCHI-noNMF": "MOCHI w/o NMF prior"}


def load_grade():
    a = pd.read_csv(R.EXT / "final_down_grade_lgg" / "downstream_auc.tsv", sep="\t")
    a["base"] = a.method.str.replace(r"-s\d$", "", regex=True)
    return a


def grade_table():
    a = load_grade()
    rows = []
    for b, lab in GRADE_ROWS.items():
        r = {"Method": lab}
        for tgt, col in (("rna", "Imputed RNA"), ("protein", "Imputed protein"), ("methyl", "Imputed methylation")):
            z = a[(a.base == b) & (a.imputed == tgt)]
            if z.empty:
                r[col] = "–"
            elif len(z) == 1:
                r[col] = f"{z.auc.iloc[0]:.3f} [{z.ci_lo.iloc[0]:.3f}, {z.ci_hi.iloc[0]:.3f}]"
            else:
                r[col] = f"{z.auc.mean():.3f} ± {z.auc.std():.3f}"
        rows.append(r)
    return pd.DataFrame(rows)


def _holm(p):
    """Holm 보정 p 값 (입력 순서 유지)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1.0)
    out = np.empty(len(p))
    out[order] = adj
    return out


PAIRED_MECHS = ["block", "mcar", "mnar", "lod"]


def paired_raw(s, models=None, other="MIMIR"):
    """암종을 짝으로 한 검정 (n = 암종 수). 조건(기전 × 결측률)마다 암종별 층 평균 z-RMSE 의 세 시드 평균을
    model − other 로 빼고, 차이의 평균과 t 분포 95% 구간, 짝 t 검정, Wilcoxon 부호순위 검정(정확, 양측)을 낸다.
    Holm 보정은 모형별로 그 모형의 모든 조건(16개)에 대해 한다."""
    rows = []
    for a in (models or [FINAL, NORESID]):
        part = []
        for mech in PAIRED_MECHS:
            for r in ([1.0] if mech == "block" else RATES):
                p = pivot(s, mech, r, [a, other])
                x = (p[a] - p[other]).to_numpy()
                assert len(x) == len(COHS) and np.isfinite(x).all(), f"{a} {mech} {r}: 암종 값 빠짐"
                lo, hi = stats.t.interval(0.95, len(x) - 1, x.mean(), stats.sem(x))
                part.append({"model": a, "mechanism": mech, "rate": r, "n": len(x), "diff": x.mean(),
                             "lo": lo, "hi": hi, "n_lower": int((x < 0).sum()),
                             "p_t": stats.ttest_1samp(x, 0).pvalue,
                             "p_w": stats.wilcoxon(x, method="exact").pvalue})
        part = pd.DataFrame(part)
        part["p_t_holm"] = _holm(part.p_t)
        part["p_w_holm"] = _holm(part.p_w)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def fmt_p(v):
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def paired_table(s, other="MIMIR"):
    t = paired_raw(s, other=other)
    sg = lambda v: ("+" if v >= 0 else "−") + f"{abs(v):.4f}"      # noqa: E731
    return pd.DataFrame({
        "Model": t.model.map(LABEL),
        "Mechanism": t.mechanism.map({**MECH, "lod": "Detection-limit MNAR"}),
        "Missing rate": [rate_label(m, r) for m, r in zip(t.mechanism, t.rate)],
        "Cohorts": t.n,
        f"Mean difference (model − {LABEL[other]})": t["diff"].map(sg),
        "95% CI": [f"{sg(a)} to {sg(b)}" for a, b in zip(t.lo, t.hi)],
        "Cohorts with model lower": t.n_lower,
        "Paired t-test p": t.p_t.map(fmt_p), "Holm-adjusted p (t-test)": t.p_t_holm.map(fmt_p),
        "Wilcoxon signed-rank p (exact)": t.p_w.map(fmt_p), "Holm-adjusted p (Wilcoxon)": t.p_w_holm.map(fmt_p),
    })


def long_table(s):
    t = s.copy()
    t["cohort"] = t.cohort.str.upper()
    t["method"] = t.method.map(lambda m: LABEL.get(m, m))
    return t.rename(columns={"mean": "z_rmse_mean", "sd": "z_rmse_sd_model_seeds", "n": "n_model_seeds"}).round(6)


def sheets():
    """(시트 이름, 표, 설명) 목록. build_tables_ext.py 가 엑셀과 tables_md 에 쓴다."""
    d, per_seed, s = load()
    a = load_grade()
    src0 = ("Seed 0: results/{current,ext}/final_bench_<coh>, results/ext/final_{lod,official,official_lod}_<coh>; "
            "seeds 1, 2: results/ext/seeds/final_bseed_<coh>_s<k>.")
    return [
        ("G1_baseline_seeds", seeds_table(s),
         "Stage G. Stochastic baselines (MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans; default settings) trained with three "
         "seeds, next to MOCHI. Layer-average test z-RMSE, mean ± SD over model seeds (mask seeds averaged first). "
         "These three-seed means are the baseline values in the T1–T5 and E sheets. The seed-0 MIMIR run seeded torch "
         "only and the seed-0 PIMMS-DAE run was unseeded; seeds 1 and 2 fix random, numpy and torch. " + src0),
        ("G1_seed_shift", seed_shift(per_seed),
         "Three-seed mean minus the seed-0 value of each stochastic baseline, over all cohorts, mechanisms and missing "
         "rates (layer average), and the SD over the three seeds."),
        ("G1_best_3seed", winners(s, ["block", "mcar", "mnar", "lod"]),
         "Best method per cohort (lowest layer-average z-RMSE) when stochastic baselines are averaged over three seeds. "
         "Compared methods: Mean, KNN, softImpute, softImpute-concat, Ridge 1→1, Ridge 2→1, TOBMI, PIMMS-DAE, OmicsNMF, "
         "OmiTrans, MIMIR, MOCHI w/o NMF residual, MOCHI."),
        ("G2_lod_definitions_best", winners(s, LODS),
         "Detection-limit MNAR under four definitions: best method per cohort by missing rate. Main: per feature, the "
         "lowest fraction r of observed evaluation-split values. Layer-wide threshold: one r-quantile of all observed "
         "cells of the layer on the original scale. Training-split threshold: per-feature r-quantile of the training "
         "split applied to the evaluation split. Noisy boundary: main rule after adding N(0, 0.5²) noise (z units) to "
         "the values before ranking, three mask seeds. Source: results/ext/final_lodvar_<coh>, results/ext/final_lod_<coh>."),
        ("G2_lod_definitions_mean8", lod_mean8(s),
         "Layer-average z-RMSE averaged over the eight cohorts, by detection-limit definition, method and missing rate "
         "(stochastic baselines: three-seed means)."),
        ("G2_lod_MOCHI_vs_Ridge", lod_gap(s),
         "MOCHI minus Ridge 2→1 (layer-average z-RMSE) per detection-limit definition and missing rate; negative means "
         "MOCHI is lower. Mean, minimum and maximum over cohorts."),
        ("G2_lod_masked_fraction", masked_fraction(d),
         "Fraction of observed cells actually masked under each detection-limit definition (range over cohorts and layers)."),
        ("G3_tuning_selection", selection_table(),
         "Hyperparameter search for OmicsNMF and OmiTrans: nine-point grid per method (OmicsNMF learning rate "
         "{5e-5, 2e-4, 1e-3} × MSE weight M {0.1, 1, 10}; OmiTrans learning rate {5e-5, 2e-4, 1e-3} × λ_dist "
         "{10, 100, 1000}), up to 300 epochs, early stopping on validation z-RMSE (patience 15), seed 0. The config with "
         "the lowest validation z-RMSE was selected per cohort and translation pair; the test split was not used. "
         "Source: results/ext/official_grid/grid_val.tsv, results/ext/official_tuned/selection.tsv."),
        ("G3_tuned_vs_default", tuned_table(s),
         "Test z-RMSE (layer average) of OmicsNMF and OmiTrans at default settings and after the search, mean ± SD over "
         "three seeds, next to Ridge 2→1, MIMIR and MOCHI. Source: results/ext/final_tuned_<coh>_s<k>."),
        ("G3_best_tuned", winners(s, ["block", "mcar", "mnar"] + LODS, MAIN_TUNED),
         "Best method per cohort when OmicsNMF and OmiTrans are replaced by their tuned versions (other baselines as in "
         "G1_best_3seed)."),
        ("G4_LGG_grade", grade_table(),
         f"LGG histological grade G3 versus G2 ({int(a.n_pos.iloc[0])} positives / {int(a.n_eval.iloc[0])} evaluated "
         "patients), used because LGG has no stage variable. AUROC with one layer imputed; single runs with 95% "
         "bootstrap interval (2,000 resamples), MOCHI variants as mean ± SD over three seeds. "
         "Source: results/ext/final_down_grade_lgg/downstream_auc.tsv."),
        ("G5_paired_MOCHI_vs_MIMIR", paired_table(s),
         "Paired tests across cohorts, MOCHI (and MOCHI w/o NMF residual) against MIMIR. The unit is the cohort (n = 8): "
         "for each mechanism and missing rate the layer-average test z-RMSE, averaged over three training seeds, is "
         "paired by cohort and the difference model − MIMIR is tested against zero; negative means the model is lower. "
         "95% CI from the t distribution (7 d.f.); two-sided paired t-test and exact Wilcoxon signed-rank test. With "
         "eight cohorts the smallest possible two-sided Wilcoxon p is 2/256 = 0.008, reached when all eight differences "
         "have the same sign. Holm adjustment over the 16 conditions of each model; because of that floor no "
         "Holm-adjusted Wilcoxon p can fall below 0.125. Source: same files as G1_baseline_seeds."),
        ("G_long", long_table(s),
         "All stage-G conditions in long form: cohort × method × mechanism × rate × layer, mean and SD over model seeds "
         "(same content as paper/final_ext/stage_g_long.tsv)."),
    ]
