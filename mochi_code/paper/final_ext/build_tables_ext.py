#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""확장 실험 표 묶음: paper/final_ext/MOCHI_results_tables_ext.xlsx 와 tables_md/.

  1) 여덟 암종 통합본(all8/, paper/final/make_tables.py 를 여덟 암종으로 돌린 것)의 시트를 그대로 옮긴다.
     벤치마크 시트(T1–T5)의 확률적 비교군(MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans)은 학습 시드 세 개의 평균이다
     (results/ext/_all3, scripts/merge_baseline_seeds.py). 기존 세 암종의 행은 그 네 방법의 값만 빼면
     paper/final/MOCHI_results_tables.xlsx 와 같아야 하며, 끝에서 시트마다 대조한다.
  2) 새 실험 시트 E1–E6 (검출 한계형 MNAR, 그 조건의 7-arm 제거실험, 검사 분할 계수 상관,
     OmicsNMF·OmiTrans 공식 구현)를 덧붙인다. 수치는 ext_data.py 가 결과 파일에서 읽은 값이다.
  3) 단계 G 시트 G1–G5, G_long (암종을 짝으로 한 MOCHI 대 MIMIR 검정 G5 포함; 비교군 학습 시드 3개, 검출 한계형의 다른 정의, OmicsNMF·OmiTrans 격자 탐색,
     LGG 등급 과제)을 덧붙인다. 수치는 stage_g_data.py 가 EXT_REPORT_ADD.md 와 같은 방식으로 읽은 값이다.
실행:  python paper/final_ext/build_tables_ext.py        (먼저 all8/ 을 만들어 둔다. EXT_REPORT.md 참고)
"""
import shutil
import sys
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_data as E  # noqa: E402
import stage_g_data as G  # noqa: E402

ALL8 = HERE / "all8"
OUT = HERE / "MOCHI_results_tables_ext.xlsx"
MD = HERE / "tables_md"
OLD_XLSX = HERE.parent / "final" / "MOCHI_results_tables.xlsx"


def lod_curve(b):
    """검출 한계형 MNAR, 층 평균 z-RMSE, 결측률 × 암종 × 방법."""
    x = b[(b.mechanism == "lod") & (b.modality == "avg")]
    order = [m for m in E.CELL_ROWS if m in set(x.method)]
    t = x.pivot_table(index=["cohort", "rate"], columns="method", values="z_rmse")[order]
    best = t.idxmin(axis=1).map(lambda m: E.LABEL.get(m, m))
    t = t.round(3).rename(columns=lambda m: E.LABEL.get(m, m))
    t["Best"] = best
    t = t.reset_index()
    t["cohort"] = pd.Categorical(t.cohort, E.COHS, ordered=True)
    t = t.sort_values(["cohort", "rate"])
    t["cohort"] = t.cohort.map(E.U)
    return t.rename(columns={"cohort": "Cohort", "rate": "Missing rate"})


def official_cell(b):
    """공식 구현 두 방법과 통합 모형의 칸 결측 오차 (층 평균), 세 기전, 결측률 30 %."""
    ms = ["OmicsNMF-official", "OmiTrans-official", "Ridge-2to1", "MIMIR", E.NORESID, E.FINAL]
    x = b[(b.missing == "cell") & (b.modality == "avg") & (b.rate.sub(0.3).abs() < 1e-9) & b.method.isin(ms)]
    t = x.pivot_table(index=["mechanism", "method"], columns="cohort", values="z_rmse").round(3).reset_index()
    t["mechanism"] = pd.Categorical(t.mechanism, ["mcar", "mnar", "lod"], ordered=True)
    t["method"] = pd.Categorical(t.method, ms, ordered=True)
    t = t.sort_values(["mechanism", "method"])
    t["mechanism"] = t.mechanism.map({"mcar": "MCAR", "mnar": "Rank-based MNAR", "lod": "Detection-limit MNAR"})
    t["method"] = t.method.map(lambda m: E.LABEL.get(m, m))
    return t.rename(columns={"mechanism": "Mechanism", "method": "Method", **E.U})[
        ["Mechanism", "Method"] + [E.U[c] for c in E.COHS if c in t.columns]]


def new_sheets():
    b, ctl, w = E.load_bench(), E.load_ctl(), E.load_wcorr()
    w_all = w.rename(columns={"wcorr": "W corr (mean over components)"}).drop(columns=["ckpt"])
    return [
        ("E1_LOD_rate_curve", lod_curve(b),
         "Detection-limit MNAR (new). For each feature the lowest q fraction of observed test cells is masked "
         "(missingness.lod_mask; deterministic, one mask seed, 3 training seeds). Layer-average z-RMSE by missing rate; "
         "MOCHI, MIMIR, PIMMS-DAE and OmicsNMF are means over 3 training seeds. "
         "Best = lowest method in the row. Source: results/ext/seeds3/final_lod_<coh>/eval_summary.tsv, "
         "results/ext/seeds3/final_official_lod_<coh>/ (OmicsNMF, OmiTrans outside BRCA)."),
        ("E2_LOD_by_layer", E.supp_lod_by_layer(b),
         "Detection-limit MNAR by layer (protein, RNA, methylation, average) and missing rate. "
         "MOCHI variants and the stochastic baselines (MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans): mean ± SD over 3 "
         "training seeds. Same sources as E1."),
        ("E3_ablation_3mech", E.table_ablation(ctl),
         "Seven-arm NMF-channel ablation under block missingness (average of three layers), rank-based MNAR 30% and "
         "detection-limit MNAR 30%, mean over 3 training seeds. Sources: final_ctl_<coh>/eval_summary.tsv "
         "(results/current for BRCA/LUAD/KIRC, results/ext otherwise), results/ext/final_ctl_lod_<coh>/."),
        ("E4_wcorr_summary", E.supp_wcorr(w),
         "Coefficient-head readout: Pearson correlation between predicted and true NMF coefficients of a withheld "
         "layer, averaged over components; mean ± SD over 3 training seeds, on the training and the test split. "
         "Source: results/ext/final_wcorr/<coh>.tsv (eval_wcorr.py)."),
        ("E4b_wcorr_by_seed", w_all,
         "Same readout, one row per cohort × model × seed × split × layer (n = patients; min/max over components)."),
        ("E5_official_block", E.supp_official(b),
         "OmicsNMF and OmiTrans (authors' code, default settings, one-to-one translation; mean over source layers and "
         "over 3 training seeds) against Ridge 1→1, block z-RMSE on test. "
         "Source: results/ext/seeds3/final_bench_brca, results/ext/seeds3/final_official_<coh>/."),
        ("E6_official_cell30", official_cell(b),
         "Cell-wise z-RMSE at 30% (layer average) for the two official implementations next to Ridge 2→1, MIMIR and "
         "MOCHI, under the three mechanisms. Means over 3 training seeds (Ridge 2→1 is deterministic)."),
    ]


def write_sheet(wb, name, df):
    ws = wb.create_sheet(name)
    ws.append(list(df.columns))
    for r in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in r])
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    for i, col in enumerate(df.columns, 1):
        width = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)])
        ws.column_dimensions[get_column_letter(i)].width = min(max(8, width + 2), 34)
    ws.freeze_panes = "A2"


def to_md(df):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and pd.isna(v)) else str(v) for v in r) + " |")
    return "\n".join(out) + "\n"


STOCH_COLS = {"MIMIR", "PIMMS-DAE", "OmicsNMF", "OmiTrans", "Δ vs MIMIR (MOCHI − MIMIR)"}


def _mask_stochastic(d):
    """확률적 비교군의 값을 지운 사본. 넓은 표는 그 방법의 열을, 긴 표(Method 열)는 그 방법의 행을 지운다.
    한 칸만 채워진 설명 행도 뺀다 (비교군 시드 수를 적은 설명이 달라졌다)."""
    d = d.copy()
    h0 = next(i for i in range(len(d)) if (d.iloc[i] != "").sum() > 1)      # 머리글 행 (설명 행과 빈 행 다음)
    hdr = d.iloc[h0].tolist()
    for j, h in enumerate(hdr):
        if h in STOCH_COLS:
            d.iloc[h0 + 1:, j] = ""
    if "Method" in hdr:
        d = d[~d.iloc[:, hdr.index("Method")].isin(STOCH_COLS)]
    return d[(d != "").sum(axis=1) > 1]


def check_old(new_path):
    """기존 세 암종 통합본(paper/final, 비교군 시드 0 단일 실행)의 행이 새 통합본의 같은 시트에 있는지 센다.
    새 통합본은 확률적 비교군이 세 시드 평균이라 그 값이 든 행은 달라진다. 그 네 방법의 값을 지우고 다시 세어,
    나머지 값이 모두 그대로인지 확인한다."""
    old, new = pd.ExcelFile(OLD_XLSX), pd.ExcelFile(new_path)
    rows = []
    key = lambda d: set(map(tuple, d.values.tolist()))  # noqa: E731
    for s in old.sheet_names:
        if s == "README":
            continue
        a = old.parse(s, header=None, dtype=str).fillna("")
        if s not in new.sheet_names:
            rows.append((s, len(a), len(a), len(a), "sheet missing"))
            continue
        n = new.parse(s, header=None, dtype=str).fillna("")
        how = "rows"
        if a.shape[1] != n.shape[1]:      # 암종이 열로 늘어난 시트: 기존 열(머리글 기준)의 값이 같은지 본다
            ah, nh = a.iloc[0].tolist(), n.iloc[0].tolist()
            keep = [nh.index(h) for h in ah if h in nh]
            if len(keep) != len(ah):
                rows.append((s, len(a), len(a), len(a), "columns differ"))
                continue
            n = n.iloc[:, keep]
            n.columns = a.columns
            how = "rows on shared columns"
        miss = len(key(a) - key(n))
        miss_masked = len(key(_mask_stochastic(a)) - key(_mask_stochastic(n)))
        rows.append((s, len(a), miss, miss_masked, how))
    return pd.DataFrame(rows, columns=["Sheet", "Rows in paper/final", "Rows that differ",
                                       "Rows that differ outside MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans", "Compared"])


def main():
    src = ALL8 / "MOCHI_results_tables.xlsx"
    shutil.copyfile(src, OUT)
    wb = openpyxl.load_workbook(OUT)
    readme = wb["README"]
    sheets = new_sheets()
    for i, (name, df, desc) in enumerate(sheets, 1):
        write_sheet(wb, name, df)
        readme.append([f"Extension E{i}" if not name[2].isalpha() else "Extension", name, desc])
    g_sheets = G.sheets()
    for name, df, desc in g_sheets:
        write_sheet(wb, name, df)
        readme.append(["Stage G", name, desc])
    readme.append(["Scope", "(all sheets)",
                   "T* and Data_cohorts sheets: eight cohorts (BRCA, LUAD, KIRC from results/current; LGG, BLCA, HNSC, "
                   "STAD, THCA from results/ext), built by paper/final/make_tables.py with MOCHI_TABLES_COHS set to the "
                   "eight cohorts. In those sheets 'MOCHI (full)' is the model with the NMF residual (c3). In the benchmark sheets "
                   "(T1–T5, E1, E2, E5, E6) MIMIR, PIMMS-DAE, OmicsNMF and OmiTrans are means over three training seeds "
                   "(results/ext/seeds3, scripts/merge_baseline_seeds.py); in paper/final/MOCHI_results_tables.xlsx they "
                   "are the first run only. Biology, downstream and survival sheets (T8, T10–T13) use one MIMIR run."])
    wb.save(OUT)

    MD.mkdir(exist_ok=True)
    for f in sorted((ALL8 / "tables_md").glob("*.md")):
        shutil.copyfile(f, MD / f.name)
    for name, df, desc in sheets + [g for g in g_sheets if g[0] != "G_long"]:      # G_long 은 stage_g_long.tsv 로 충분
        (MD / f"{name}.md").write_text(f"**{name}.** {desc}\n\n" + to_md(df), encoding="utf-8")

    chk = check_old(OUT)
    chk.to_csv(HERE / "check_old_tables.tsv", sep="\t", index=False)
    print(chk.to_string(index=False))
    print("saved", OUT, "| sheets:", len(wb.sheetnames))


if __name__ == "__main__":
    main()
