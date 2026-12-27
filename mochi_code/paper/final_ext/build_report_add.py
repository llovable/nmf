#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""단계 G(2026-12-22) 보고서: 비교군 학습 시드 3개, 검출 한계형의 다른 정의, OmicsNMF·OmiTrans
격자 탐색, LGG 등급 과제.  →  paper/final_ext/EXT_REPORT_ADD.md, tables_md/G*.md, stage_g_long.tsv

모든 수치는 결과 파일에서 읽는다. 없는 파일은 "없음"으로 적는다.
    python paper/final_ext/build_report_add.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CUR, EXT = ROOT / "results" / "current", ROOT / "results" / "ext"
OUT = Path(__file__).resolve().parent
OLD = ["brca", "luad", "kirc"]
COHS = OLD + ["lgg", "blca", "hnsc", "stad", "thca"]
FINAL, NORESID = "MOCHI-resid", "MOCHI"
SEEDED = ["MIMIR", "PIMMS-DAE", "OmicsNMF-official", "OmiTrans-official"]
OFFICIAL = ["OmicsNMF-official", "OmiTrans-official"]
LABEL = {"mean": "Mean", "KNN": "KNN", "softImpute": "softImpute", "softImpute-concat": "softImpute-concat",
         "Ridge-1to1": "Ridge 1→1", "Ridge-2to1": "Ridge 2→1", "TOBMI-2to1": "TOBMI",
         "PIMMS-DAE": "PIMMS-DAE", "OmicsNMF-official": "OmicsNMF", "OmiTrans-official": "OmiTrans",
         "OmicsNMF-tuned": "OmicsNMF (tuned)", "OmiTrans-tuned": "OmiTrans (tuned)",
         "MIMIR": "MIMIR", NORESID: "MOCHI w/o NMF residual", FINAL: "MOCHI"}
MECH = {"block": "블록", "mcar": "MCAR", "mnar": "순위 MNAR", "lod": "검출 한계(특징별, 평가 분할)",
        "lod_global": "검출 한계(층 전체 기준값)", "lod_train": "검출 한계(학습 분할 기준값)",
        "lod_soft": "검출 한계(확률적 경계)"}
# 주 비교에 넣는 방법. 제거실험용 변형(noTok 등)과 AE-only 는 뺀다.
MAIN = ["mean", "KNN", "softImpute", "softImpute-concat", "Ridge-1to1", "Ridge-2to1", "TOBMI-2to1",
        "PIMMS-DAE", "OmicsNMF-official", "OmiTrans-official", "MIMIR", NORESID, FINAL]
missing_files = []


def root(c):
    return CUR if c in OLD else EXT


def read(p, coh, src, keep=None, rename=None):
    p = Path(p) / "eval_raw.tsv"
    if not p.is_file():
        missing_files.append(str(p.relative_to(ROOT)))
        return None
    d = pd.read_csv(p, sep="\t")
    two = d.method.isin(["Ridge", "TOBMI"])
    d.loc[two, "method"] = d.loc[two, "method"] + "-" + d.loc[two, "setting"]
    if keep is not None:
        d = d[d.method.isin(keep)]
    if rename:
        d = d.assign(method=d.method.replace(rename))
    return d.assign(cohort=coh, src=src)


def load():
    parts = []
    for c in COHS:
        R = root(c)
        parts += [read(R / f"final_bench_{c}", c, "bench"),
                  read(R / f"final_c3_{c}", c, "c3", keep=[FINAL]),
                  read(EXT / f"final_lod_{c}", c, "lod"),
                  read(EXT / f"final_lodvar_{c}", c, "lodvar")]
        if c != "brca":      # BRCA 의 공식 구현 시드 0 은 bench·lod 안에 있다
            parts += [read(EXT / f"final_official_{c}", c, "official", keep=OFFICIAL),
                      read(EXT / f"final_official_lod_{c}", c, "official_lod", keep=OFFICIAL)]
        for k in (1, 2):
            parts.append(read(EXT / "seeds" / f"final_bseed_{c}_s{k}", c, f"bseed{k}", keep=SEEDED))
        for k in (0, 1, 2):
            parts.append(read(EXT / f"final_tuned_{c}_s{k}", c, f"tuned{k}", keep=OFFICIAL,
                              rename={"OmicsNMF-official": "OmicsNMF-tuned", "OmiTrans-official": "OmiTrans-tuned"}))
    d = pd.concat([p for p in parts if p is not None], ignore_index=True)
    key = ["cohort", "method", "mechanism", "rate", "mask_seed", "model_seed", "missing", "modality"]
    dup = d.duplicated(key, keep=False)
    if dup.any():       # 같은 조건이 두 파일에 있으면 값이 같은지 확인하고 하나만 남긴다
        spread = d[dup].groupby(key).z_rmse.agg(lambda x: x.max() - x.min()).max()
        print(f"중복 행 {int(dup.sum())}개, 값 차이 최댓값 {spread:.2g}")
        d = d.drop_duplicates(key)
    return d


def summarise(d):
    """(암종, 방법, 기전, 결측률, 층) 마다 모델 시드별 값(마스크 시드 평균) → 시드 평균·SD·시드 수.
    블록의 층 평균은 세 타깃의 평균이다."""
    cell = d[d.mechanism != "block"]
    a = cell.groupby(["cohort", "method", "mechanism", "rate", "modality", "model_seed"]).z_rmse.mean().reset_index()
    blk = d[(d.mechanism == "block") & (d.modality != "avg")]
    b = blk.groupby(["cohort", "method", "mechanism", "rate", "modality", "model_seed"]).z_rmse.mean().reset_index()
    bavg = b.groupby(["cohort", "method", "mechanism", "rate", "model_seed"]).z_rmse.mean().reset_index().assign(modality="avg")
    per_seed = pd.concat([a, b, bavg], ignore_index=True)
    s = (per_seed.groupby(["cohort", "method", "mechanism", "rate", "modality"])
         .z_rmse.agg(mean="mean", sd="std", n="count").reset_index())
    return per_seed, s


def md(df, floatfmt="%.3f"):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "–" if not np.isfinite(v) else floatfmt % v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def pm(m, s):
    return "–" if not np.isfinite(m) else (f"{m:.3f}" if not np.isfinite(s) else f"{m:.3f} ± {s:.3f}")


def winners(s, methods, mech, rates):
    """결측률마다 층 평균 z-RMSE 가 가장 낮은 방법과 그 암종 수."""
    x = s[(s.mechanism == mech) & (s.modality == "avg") & s.method.isin(methods)]
    rows = []
    for r in rates:
        piv = x[np.isclose(x.rate, r)].pivot(index="cohort", columns="method", values="mean").reindex(COHS)
        piv = piv.dropna(how="all")
        if piv.empty:
            continue
        w = piv.idxmin(axis=1).map(LABEL).value_counts()
        fin = int((piv.idxmin(axis=1) == FINAL).sum())
        rows.append({"결측률": f"{r:.0%}" if mech != "block" else "–", "암종 수": len(piv), "MOCHI 최저": fin,
                     "최저 방법(암종 수)": ", ".join(f"{k} {v}" for k, v in w.items())})
    return pd.DataFrame(rows)


def main():
    d = load()
    per_seed, s = summarise(d)
    (OUT / "tables_md").mkdir(exist_ok=True)
    s.to_csv(OUT / "stage_g_long.tsv", sep="\t", index=False, float_format="%.6f")
    RATES = [0.1, 0.3, 0.5, 0.7, 0.9]
    L = []
    w = L.append
    w("# MOCHI 추가 실험 보고서 2 (단계 G: 비교군 시드, 검출 한계형 정의, 격자 탐색, LGG 등급)\n")
    w("작성 2026-12-22. `paper/final_ext/build_report_add.py`가 결과 파일을 읽어 만든다. "
      "수치는 모두 실행해 나온 파일의 값이다. 정리한 긴 표는 `paper/final_ext/stage_g_long.tsv`.\n")
    w("이름 규칙은 앞 보고서와 같다: **MOCHI** = 잔차 포함 최종 모형(c3, 파일의 `MOCHI-resid`), "
      "**MOCHI w/o NMF residual** = c2(파일의 `MOCHI`). MOCHI의 체크포인트와 설정은 바꾸지 않았다.\n")

    # ---------------- 1. 비교군 시드 ----------------
    w("## 1. 비교군 학습 시드 3개\n")
    w("대상: 학습이 확률적인 MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans (기본 설정). 나머지 비교군(평균, KNN, "
      "softImpute, Ridge, TOBMI)은 결정적이라 시드가 없다. 시드 0은 기존 실행이고 시드 1, 2를 새로 학습했다. "
      "기존 시드 0의 MIMIR는 torch 시드만 준 실행이고 PIMMS-DAE는 시드를 주지 않은 실행이라, 시드 0은 그대로 재현되지 않는다. "
      "시드 1, 2는 random·numpy·torch를 모두 고정했다.\n")
    w("출처: 시드 0 `results/{current,ext}/final_bench_<암종>`, `results/ext/final_{lod,official,official_lod}_<암종>`; "
      "시드 1, 2 `results/ext/seeds/final_bseed_<암종>_s<k>`.\n")
    conds = [("block", 1.0, "블록"), ("mcar", 0.3, "MCAR 30%"), ("mnar", 0.3, "순위 MNAR 30%"), ("lod", 0.3, "검출 한계 30%")]
    for mech, rate, lab in conds:
        x = s[(s.mechanism == mech) & np.isclose(s.rate, rate) & (s.modality == "avg")]
        rows = []
        for m in SEEDED + [NORESID, FINAL]:
            r = {"Method": LABEL[m]}
            for c in COHS:
                y = x[(x.method == m) & (x.cohort == c)]
                r[c.upper()] = pm(y["mean"].iloc[0], y["sd"].iloc[0]) + (f" (n={int(y['n'].iloc[0])})" if len(y) and y['n'].iloc[0] != 3 else "") if len(y) else "–"
            rows.append(r)
        t = pd.DataFrame(rows)
        w(f"### 1.{conds.index((mech, rate, lab)) + 1} {lab} (층 평균 z-RMSE, 모델 시드 평균 ± SD)\n")
        w(md(t) + "\n")
        (OUT / "tables_md" / f"G1_seeds_{mech}.md").write_text(md(t) + "\n")
    # 시드 0 단일 값과 세 시드 평균의 차이
    x = per_seed[per_seed.method.isin(SEEDED) & (per_seed.modality == "avg")]
    s0 = x[x.model_seed == 0].set_index(["cohort", "method", "mechanism", "rate"]).z_rmse
    m3 = x.groupby(["cohort", "method", "mechanism", "rate"]).z_rmse.agg(["mean", "std", "count"])
    j = m3.join(s0.rename("seed0")).dropna(subset=["seed0"])
    j = j[j["count"] == 3]
    if len(j):
        j["shift"] = j["mean"] - j["seed0"]
        g = j.reset_index().groupby("method").agg(조건수=("shift", "size"), 평균이동=("shift", "mean"),
                                                   최대절대이동=("shift", lambda v: v.abs().max()),
                                                   시드SD중앙값=("std", "median"), 시드SD최대=("std", "max")).reset_index()
        g["method"] = g.method.map(LABEL)
        w("### 1.5 시드 0 단일 값 대비 세 시드 평균의 이동 (층 평균, 모든 암종·기전·결측률)\n")
        w(md(g, "%.4f") + "\n")
    w("### 1.6 세 시드 평균으로 다시 센 최저 방법 (여덟 암종)\n")
    for mech in ("block", "mcar", "mnar", "lod"):
        t = winners(s, MAIN, mech, [1.0] if mech == "block" else RATES)
        w(f"**{MECH[mech]}**\n\n" + md(t) + "\n")

    # ---------------- 2. 검출 한계형 정의 ----------------
    w("## 2. 검출 한계형의 다른 정의\n")
    w("기존 정의(`lod`): 특징마다 평가 분할 관측값의 낮은 쪽 rate 비율을 전부 가린다. 추가한 세 정의 "
      "(`missingness.py`):\n\n"
      "- `lod_global` 층 전체 기준값: 층의 관측 칸 전체에서 원척도 값의 rate 분위수 하나를 기준으로 그보다 낮은 칸을 가린다. 평균이 낮은 특징은 통째로 가려진다. 결정적.\n"
      "- `lod_train` 학습 분할 기준값: 특징마다 학습 분할의 rate 분위수를 기준으로 평가 분할에서 그보다 낮은 칸을 가린다. 실제 가려지는 비율은 rate와 조금 다르다. 결정적.\n"
      "- `lod_soft` 확률적 경계: 기존 정의에서 순위를 매기기 전에 값에 N(0, 0.5²) 잡음(z 단위)을 더한다. 마스크 시드 3개. 잡음 크기 0.5는 실행 전에 정한 값 하나이고 다른 값은 돌리지 않았다.\n")
    w("출처: `results/ext/final_lodvar_<암종>` (모든 방법, MOCHI 시드 3개). 비교군은 세 시드 평균(1절), "
      "KNN·softImpute는 시드 없음.\n")
    for mech in ("lod", "lod_global", "lod_train", "lod_soft"):
        t = winners(s, MAIN, mech, RATES)
        w(f"### {MECH[mech]}: 결측률별 최저 방법\n\n" + (md(t) if len(t) else "결과 없음") + "\n")
        if len(t):
            (OUT / "tables_md" / f"G2_{mech}_winners.md").write_text(md(t) + "\n")
    w("### 정의별 여덟 암종 평균 z-RMSE (층 평균)\n")
    x = s[s.mechanism.isin(["lod", "lod_global", "lod_train", "lod_soft"]) & (s.modality == "avg") & s.method.isin(MAIN)]
    for mech in ("lod", "lod_global", "lod_train", "lod_soft"):
        y = x[x.mechanism == mech]
        if y.empty:
            continue
        full = y.groupby(["method", "rate"]).cohort.nunique().reset_index()
        piv = y.groupby(["method", "rate"])["mean"].mean().unstack("rate").reindex(MAIN).dropna(how="all")
        piv.columns = [f"{r:.0%}" for r in piv.columns]
        piv.insert(0, "Method", [LABEL[m] for m in piv.index])
        w(f"**{MECH[mech]}** (암종 수 최소 {int(full.cohort.min())})\n\n" + md(piv.reset_index(drop=True)) + "\n")
        (OUT / "tables_md" / f"G2_{mech}_mean8.md").write_text(md(piv.reset_index(drop=True)) + "\n")
    w("### 최종 모형 − Ridge 2→1 (층 평균 z-RMSE 차이, 음수면 MOCHI가 낮음)\n")
    rows = []
    for mech in ("lod", "lod_global", "lod_train", "lod_soft"):
        for r in RATES:
            y = x[(x.mechanism == mech) & np.isclose(x.rate, r)].pivot(index="cohort", columns="method", values="mean")
            if FINAL not in y or "Ridge-2to1" not in y:
                continue
            dlt = (y[FINAL] - y["Ridge-2to1"]).dropna()
            rows.append({"정의": MECH[mech], "결측률": f"{r:.0%}", "암종 수": len(dlt), "평균 차이": dlt.mean(),
                         "최소": dlt.min(), "최대": dlt.max(), "MOCHI가 낮은 암종 수": int((dlt < 0).sum())})
    if rows:
        w(md(pd.DataFrame(rows)) + "\n")
    # 실제 가려진 비율
    n = d[(d.method == "mean") & d.mechanism.str.startswith("lod") & (d.modality != "avg")]
    if len(n):
        tot = d[(d.method == "mean") & (d.mechanism == "block") & (d.modality != "avg")].groupby(["cohort", "modality"]).n_cells.first()
        n = n.groupby(["mechanism", "rate", "cohort", "modality"]).n_cells.mean().reset_index()
        n["frac"] = n.apply(lambda r: r.n_cells / tot.get((r.cohort, r.modality), np.nan), axis=1)
        t = n.groupby(["mechanism", "rate"]).frac.agg(["min", "mean", "max"]).reset_index()
        t["mechanism"] = t.mechanism.map(MECH)
        t["rate"] = t.rate.map(lambda r: f"{r:.0%}")
        t.columns = ["정의", "목표 결측률", "실제 최소", "실제 평균", "실제 최대"]
        w("### 실제로 가려진 비율 (관측 칸 대비, 암종·층에 걸친 범위)\n\n" + md(t) + "\n")

    # ---------------- 3. 격자 탐색 ----------------
    w("## 3. OmicsNMF·OmiTrans 하이퍼파라미터 탐색\n")
    w("격자(방법당 9점, 시드 0): OmicsNMF 학습률 {5e-5, 2e-4, 1e-3} × MSE 가중 M {0.1, 1, 10}; "
      "OmiTrans 학습률 {5e-5, 2e-4, 1e-3} × λ_dist {10, 100, 1000}. 에폭 상한 300(기본 실행은 80/100), "
      "조기 종료 기준은 기본 실행과 같다(검증 z-RMSE, patience 15). 쌍(소스→타깃)마다 검증 z-RMSE가 가장 낮은 "
      "설정을 고르고, 그 설정으로 시드 1, 2를 더 학습했다. 검사 분할은 선택에 쓰지 않았다. "
      "격자 안의 기본값 점(5e-5·0.1, 2e-4·100)도 에폭 상한이 300이라 기존 기본 실행과 같지 않다.\n")
    w("출처: `results/ext/official_grid/grid_val.tsv`, `results/ext/official_tuned/selection.tsv`, "
      "`results/ext/final_tuned_<암종>_s<k>`.\n")
    sel = EXT / "official_tuned" / "selection.tsv"
    if sel.is_file():
        se = pd.read_csv(sel, sep="\t")
        gv = pd.read_csv(EXT / "official_grid" / "grid_val.tsv", sep="\t")
        cnt = se.groupby(["method", "config"]).size().reset_index(name="선택된 (암종, 쌍) 수").sort_values(
            ["method", "선택된 (암종, 쌍) 수"], ascending=[True, False])
        w("### 3.1 선택된 설정의 분포 (24개 = 암종 8 × 쌍 3)\n\n" + md(cnt) + "\n")
        dflt = {"omicsnmf": "onmf_lr5e-5_M0.1", "omitrans": "ot_lr2e-4_lam100"}
        gd = gv[gv.apply(lambda r: r.config == dflt[r.method], axis=1)].set_index(["cohort", "method", "pair"]).val_z_rmse
        se2 = se.set_index(["cohort", "method", "pair"])
        cmp_ = pd.DataFrame({"best": se2.val_z_rmse, "grid_default": gd}).dropna()
        cmp_["gain"] = cmp_.best - cmp_.grid_default
        t = cmp_.reset_index().groupby("method").agg(조합수=("gain", "size"), 검증_기본점=("grid_default", "mean"),
                                                     검증_선택=("best", "mean"), 평균차이=("gain", "mean"),
                                                     최대개선=("gain", "min")).reset_index()
        w("### 3.2 검증 z-RMSE: 격자의 기본값 점 대비 선택된 설정 (쌍 단위 평균)\n\n" + md(t, "%.4f") + "\n")
        (OUT / "tables_md" / "G3_selection.md").write_text(md(se.drop(columns="ckpt"), "%.4g") + "\n")
        w("암종·쌍별 선택 내역은 `tables_md/G3_selection.md`.\n")
        w("### 3.3 검사 분할 z-RMSE: 기본 설정 대 탐색 후 (세 시드 평균 ± SD, 여덟 암종 평균은 마지막 열)\n")
        allc = [("block", 1.0, "블록"), ("mcar", 0.3, "MCAR 30%"), ("mnar", 0.3, "순위 MNAR 30%"),
                ("lod", 0.3, "검출 한계 30%"), ("lod", 0.5, "검출 한계 50%"), ("lod", 0.7, "검출 한계 70%")]
        for mech, rate, lab in allc:
            y = s[(s.mechanism == mech) & np.isclose(s.rate, rate) & (s.modality == "avg")]
            rows = []
            for m in ["OmicsNMF-official", "OmicsNMF-tuned", "OmiTrans-official", "OmiTrans-tuned", "Ridge-2to1", "MIMIR", FINAL]:
                r = {"Method": LABEL[m]}
                vals = []
                for c in COHS:
                    z = y[(y.method == m) & (y.cohort == c)]
                    r[c.upper()] = pm(z["mean"].iloc[0], z["sd"].iloc[0]) if len(z) else "–"
                    if len(z):
                        vals.append(z["mean"].iloc[0])
                r["Mean"] = f"{np.mean(vals):.3f}" if len(vals) == len(COHS) else "–"
                rows.append(r)
            w(f"**{lab}**\n\n" + md(pd.DataFrame(rows)) + "\n")
            (OUT / "tables_md" / f"G3_tuned_{mech}_{int(rate * 100)}.md").write_text(md(pd.DataFrame(rows)) + "\n")
        w("### 3.4 탐색 후 비교군으로 다시 센 최저 방법 (OmicsNMF·OmiTrans를 탐색 후 값으로 바꿈)\n")
        tm = [m for m in MAIN if m not in OFFICIAL] + ["OmicsNMF-tuned", "OmiTrans-tuned"]
        if s.method.isin(["OmicsNMF-tuned"]).any():
            for mech in ("block", "mcar", "mnar", "lod", "lod_global", "lod_train", "lod_soft"):
                t = winners(s, tm, mech, [1.0] if mech == "block" else RATES)
                if len(t):
                    w(f"**{MECH[mech]}**\n\n" + md(t) + "\n")
        else:
            w("탐색 후 평가 결과 없음.\n")
    else:
        w("선택 결과 파일 없음 (격자 미완료).\n")

    # ---------------- 4. LGG 등급 ----------------
    w("## 4. LGG 조직학적 등급 과제 (G3 대 G2)\n")
    w("신경교종은 TNM 병기를 쓰지 않아 TCGA LGG 임상 행렬에 `pathologic_stage`가 없다. 대신 "
      "`neoplasm_histologic_grade`의 G3(양성) 대 G2를 같은 절차(학습 분할의 실제 오믹스로 분류기 학습, "
      "검증+검사 분할에서 대상 층을 통째로 지우고 보간한 값으로 AUROC, 부트스트랩 2,000회)로 평가했다. "
      "병기가 아니라 등급이므로 다른 암종의 병기 과제와 같은 열에 놓을 때는 표시가 필요하다.\n")
    g = EXT / "final_down_grade_lgg" / "downstream_auc.tsv"
    if g.is_file():
        a = pd.read_csv(g, sep="\t")
        w(f"출처: `results/ext/final_down_grade_lgg/downstream_auc.tsv`. 평가 환자 {int(a.n_eval.iloc[0])}명, G3 {int(a.n_pos.iloc[0])}명.\n")
        a["base"] = a.method.str.replace(r"-s\d$", "", regex=True)
        name = {"oracle": "Oracle (실제 값)", "mean": "Mean", "Ridge-2to1": "Ridge 2→1", "MIMIR": "MIMIR",
                "MOCHI-resid": "MOCHI", "MOCHI": "MOCHI w/o NMF residual",
                "MOCHI-noTok": "MOCHI w/o content tokens", "MOCHI-noNMF": "MOCHI w/o NMF prior"}
        rows = []
        for b in name:
            r = {"Method": name[b]}
            for tgt in ("rna", "protein", "methyl"):
                z = a[(a.base == b) & (a.imputed == tgt)]
                if z.empty:
                    r[tgt] = "–"
                elif len(z) == 1:
                    r[tgt] = f"{z.auc.iloc[0]:.3f} [{z.ci_lo.iloc[0]:.3f}, {z.ci_hi.iloc[0]:.3f}]"
                else:
                    r[tgt] = f"{z.auc.mean():.3f} ± {z.auc.std():.3f} (시드 {len(z)})"
            rows.append(r)
        t = pd.DataFrame(rows).rename(columns={"rna": "보간 RNA", "protein": "보간 단백질", "methyl": "보간 메틸화"})
        w(md(t) + "\n")
        w("단일 실행은 AUROC [95% 부트스트랩 구간], MOCHI 계열은 학습 시드 3개의 평균 ± SD.\n")
        (OUT / "tables_md" / "G4_lgg_grade.md").write_text(md(t) + "\n")
        o = a[(a.method == "oracle") & (a.imputed == "rna")].iloc[0]
        inside = a[(a.imputed == "rna") & a.base.isin(["Ridge-2to1", "MIMIR", "MOCHI-resid"])]
        ok = bool(((inside.auc >= o.ci_lo) & (inside.auc <= o.ci_hi)).all())
        w(f"앞 보고서 4절의 판정 기준(보간 RNA, 세 보간기의 AUROC가 오라클 95% 구간 안, 오라클 하한 > 0.5)을 적용하면: "
          f"오라클 구간 [{o.ci_lo:.3f}, {o.ci_hi:.3f}], 세 보간기 모두 구간 안 = {'예' if ok else '아니오'}.\n")
    else:
        w("결과 파일 없음.\n")

    # ---------------- 5. 실행 기록 ----------------
    w("## 5. 실행 기록\n")
    tfile = EXT / "logs" / "timing.tsv"
    if tfile.is_file():
        t = pd.read_csv(tfile, sep="\t", header=None, names=["step", "tag", "seeds", "sec", "status"])
        t = t[t.step.str.match(r"(seed_|grid_|tuned_|eval_lodvar|eval_grade)")]
        g = t.groupby("step").agg(실행수=("sec", "size"), 합계초=("sec", "sum"), 실패=("status", lambda v: int((v != "ok").sum()))).reset_index()
        w(md(g) + "\n")
        bad = t[t.status != "ok"]
        if len(bad):
            w("실패한 실행: " + ", ".join(f"{r.step} {r.tag}" for r in bad.itertuples()) + "\n")
    w("명령: `tmux new -s mochi_g 'GPU=1 bash scripts/run_stage_g.sh grade seeds lodvar'`, "
      "`GPU=1 TH=4 bash scripts/run_stage_g.sh grid tuned`. GPU 1번만 사용.\n")
    if missing_files:
        w("읽지 못한 결과 파일:\n\n" + "\n".join(f"- `{m}`" for m in sorted(set(missing_files))) + "\n")
    (OUT / "EXT_REPORT_ADD.md").write_text("\n".join(L))
    print(f"saved {OUT / 'EXT_REPORT_ADD.md'}  (없는 파일 {len(set(missing_files))}개)")


if __name__ == "__main__":
    main()
