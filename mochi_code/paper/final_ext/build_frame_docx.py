#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""원고 틀(paper/final/MOCHI_JBHI_manuscript_frame_261218.docx)을 복사해 여덟 암종 결과로 채운다.

    python paper/final_ext/build_frame_docx.py   →  paper/final_ext/MOCHI_JBHI_manuscript_ext_261228.docx
(261221 판은 단계 G 반영 전 원고 틀이다. 단계 G 수치는 stage_g_data.py 가 읽는다.)

틀의 문단 번호를 기준으로 고친다 (틀이 바뀌면 이 스크립트도 맞춰야 한다). 표의 수치는 ext_data.py 가
결과 파일에서 읽고, 본문 문장에 들어가는 요약값도 여기서 같은 데이터로 계산한다.
노란 표시 문단은 저자가 정해야 할 작성 메모다.
"""
import copy
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_data as X  # noqa: E402
import stage_g_data as G  # noqa: E402

FRAME = HERE.parent / "final" / "MOCHI_JBHI_manuscript_frame_261218.docx"
OUT = HERE / "MOCHI_JBHI_manuscript_ext_261228.docx"
FIG = HERE / "figures"
F, N = X.FINAL, X.NORESID
NAMES = {"brca": "breast invasive carcinoma", "luad": "lung adenocarcinoma", "kirc": "kidney renal clear-cell carcinoma",
         "lgg": "brain lower-grade glioma", "blca": "bladder urothelial carcinoma",
         "hnsc": "head and neck squamous cell carcinoma", "stad": "stomach adenocarcinoma", "thca": "thyroid carcinoma"}


# ------------------------------------------------------------------ 문서 도우미
def set_text(p, text, memo=False):
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    for ch in list(p._p):
        if ch.tag.endswith("}hyperlink"):
            p._p.remove(ch)
    r = p.add_run(text)
    if memo:
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def add_after(p, text, style="Body Text", memo=False):
    new = copy.deepcopy(p._p)
    p._p.addnext(new)
    from docx.text.paragraph import Paragraph
    q = Paragraph(new, p._parent)
    for ch in list(q._p):
        if not ch.tag.endswith("}pPr"):
            q._p.remove(ch)
    q.style = style
    set_text(q, text, memo)
    return q


def drop(p):
    p._p.getparent().remove(p._p)


def new_table(doc, old, df, pt=8.5, first_w=None, bold_rows=()):
    """old 표 자리에 df 를 같은 표 스타일로 넣는다."""
    t = doc.add_table(rows=len(df) + 1, cols=df.shape[1])
    t._tbl.remove(t._tbl.tblPr)
    t._tbl.insert(0, copy.deepcopy(old._tbl.tblPr))
    hdr = old.rows[0]._tr.trPr
    if hdr is not None:
        t.rows[0]._tr.insert(0, copy.deepcopy(hdr))
    cells = [list(df.columns)] + df.astype(str).values.tolist()
    for i, row in enumerate(cells):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            par = c.paragraphs[0]
            par.style = "Compact"
            run = par.add_run(v)
            run.font.size = Pt(pt)
            if i == 0 or (i - 1) in bold_rows:
                run.bold = True
    if first_w:
        total = 6.27
        rest = (total - sum(first_w)) / (df.shape[1] - len(first_w))
        for j in range(df.shape[1]):
            w = Inches(first_w[j] if j < len(first_w) else rest)
            for r in t.rows:
                r.cells[j].width = w
    old._tbl.addprevious(t._tbl)
    old._tbl.getparent().remove(old._tbl)
    return t


def set_picture(p, path, width=6.2):
    for ch in list(p._p):
        if not ch.tag.endswith("}pPr"):
            p._p.remove(ch)
    p.add_run().add_picture(str(path), width=Inches(width))


# ------------------------------------------------------------------ 본문에 쓰는 요약값
def facts():
    b = X.load_bench()
    f = {}
    g = X.block_avg(b).pivot(index="cohort", columns="method", values="m").reindex(X.COHS)
    f["blk"] = g
    main = ["mean", "KNN", "softImpute", "softImpute-concat", "Ridge-1to1", "Ridge-2to1", "TOBMI-2to1", "PIMMS-DAE",
            "OmicsNMF-official", "OmiTrans-official", "MIMIR", N, F]
    f["blk_best"] = g[[m for m in main if m in g]].idxmin(axis=1)
    c = b[(b.missing == "cell") & (b.modality == "avg") & b.method.isin(main + [F + ":AE-only"])]
    f["cell"] = c.pivot_table(index=["mechanism", "rate", "cohort"], columns="method", values="z_rmse")
    f["main"] = main
    f["off"] = [x for x in X.COHS if g.loc[x].get("OmicsNMF-official", np.nan) == g.loc[x].get("OmicsNMF-official", np.nan)
                and np.isfinite(g.loc[x].get("OmicsNMF-official", np.nan))]
    f["w"] = X.load_wcorr()
    return b, f


def rng(s, d=3):
    return f"{s.min():.{d}f}–{s.max():.{d}f}"


def srng(s, d=3):
    def one(v):
        return ("+" if v >= 0 else "−") + f"{abs(v):.{d}f}"
    return f"{one(s.min())} to {one(s.max())}"


RIDGE = ["Ridge-2to1", "Ridge-1to1"]


def nbest(f, mech, rate, methods):
    p = f["cell"].loc[(mech, rate)]
    p = p[[m for m in f["main"] if m in p]]          # AE-only 는 순위에서 뺀다
    return int(p.idxmin(axis=1).isin(methods).sum())


CHECKS = []


def claim(ok, text):
    """본문에 글로 고정해 쓴 주장이 지금 결과 파일과 맞는지 기록한다. 하나라도 어긋나면 끝에서 알린다."""
    CHECKS.append((bool(ok), text))


def claims(b, f, ctl, ns):
    g, cell, main = f["blk"], f["cell"], f["main"]
    base = [m for m in main if m not in (N, F)]
    rates = (0.1, 0.3, 0.5, 0.7, 0.9)

    def best(mech, r):
        p = cell.loc[(mech, r)]
        return p[[m for m in main if m in p]].idxmin(axis=1)

    def pc(mech, r):
        return cell.loc[(mech, r)]
    n = len(X.COHS)
    for r in (0.3, 0.5):
        p = pc("mcar", r)
        claim((p[F] < p[[m for m in base if m in p]].min(1)).all(), f"MCAR {r}: MOCHI below every baseline in all cohorts")
        claim(best("mcar", r).isin([F, N]).all(), f"MCAR {r}: a MOCHI variant is best in all cohorts")
    for r in (0.3, 0.5, 0.7, 0.9):
        claim((pc("mcar", r)[F] < pc("mcar", r)["MIMIR"]).all(), f"MCAR {r}: MOCHI below MIMIR in all cohorts")
    for r in (0.7, 0.9):
        claim((best("mcar", r) == "softImpute-concat").all(), f"MCAR {r}: softImpute-concat best in all cohorts")
    claim((best("mnar", 0.1) == "MIMIR").all(), "rank MNAR 0.1: MIMIR best in all cohorts")
    for r in (0.3, 0.5, 0.7, 0.9):
        claim((best("mnar", r) == F).sum() >= 7, f"rank MNAR {r}: MOCHI best in at least 7 cohorts")
    for r in (0.3, 0.5, 0.7):
        claim((best("lod", r) == F).sum() == 0, f"detection-limit {r}: MOCHI best in no cohort")
        claim(best("lod", r).isin(["Ridge-2to1", "Ridge-1to1", "OmicsNMF-official"]).all(),
              f"detection-limit {r}: best method is ridge or OmicsNMF in all cohorts")
    for r in rates:
        claim((pc("lod", r)[F] < pc("lod", r)[N]).all(), f"detection-limit {r}: residual lowers error in all cohorts")
    claim(f["blk_best"].isin(["Ridge-2to1", "Ridge-1to1"]).all(), "block: ridge best in all cohorts")
    d = g[F] - g[N]
    sd = b[(b.method == F) & (b.mechanism == "block") & (b.modality == b.missing)].groupby("cohort").z_model_sd.mean()
    claim(d.idxmax() == "lgg" and sd.idxmax() == "lgg", "block: largest residual increase and largest seed SD are both LGG")
    if f["off"]:
        o = g.loc[f["off"]]
        claim((o[["OmicsNMF-official", "OmiTrans-official"]].min(1) > o[["Ridge-1to1", "Ridge-2to1"]].max(1)).all(),
              "block: OmicsNMF and OmiTrans behind both ridge models in every cohort they ran on")
    c7 = ctl[ctl.method.isin(X.ARMS)]
    for mech in ("mnar", "lod"):
        x = c7[(c7.mechanism == mech) & np.isclose(c7.rate, 0.3)].groupby(["cohort", "modality", "method"]).z_rmse.mean().unstack()
        dd = (x.resid - x.ctl_base).unstack()
        claim((dd["avg"] < 0).all(), f"{mech} 30%: resid arm below ctl_base in all cohorts (average)")
        claim((dd["rna"] < 0).all() and (dd["methyl"] < 0).all(), f"{mech} 30%: resid gain in RNA and methylation in all cohorts")
        if mech == "mnar":
            claim(dd["protein"].abs().max() < 0.005, f"mnar 30%: resid neutral for protein (|Δ| < 0.005), max {dd['protein'].abs().max():.4f}")
        else:
            claim((dd["protein"] > 0).all(), f"lod 30%: resid harmful for protein in all cohorts, range {dd['protein'].min():+.4f}..{dd['protein'].max():+.4f}")
    order = [c for c in ns.columns if c.startswith("n")]
    order = sorted(order, key=lambda c: int(c[1:])) + ["full"]
    claim(all((np.diff(ns.loc[c, order].dropna().values) < 0).all() for c in ns.index),
          "nsweep: block error decreases monotonically in all cohorts")
    claim(set(g[F].nsmallest(2).index) == {"lgg", "thca"} and g[F].idxmax() == "hnsc", "block: LGG, THCA easiest and HNSC hardest")
    w = f["w"]
    lay = w[(w.method == F) & (w.split == "test")].groupby("modality").wcorr.mean()
    claim(lay["methyl"] > lay["rna"] > lay["protein"], "wcorr: methylation > RNA > protein on test")
    blay = b[(b.method == F) & (b.mechanism == "block") & (b.modality == b.missing)].groupby("missing").z_rmse.mean()
    claim(blay.idxmax() == "protein", "block error: protein is the hardest layer to translate")
    wn = w[(w.method == N) & (w.split == "test")].groupby("cohort").wcorr.mean()
    wf = w[(w.method == F) & (w.split == "test")].groupby("cohort").wcorr.mean()
    claim((wn > wf).all(), "wcorr: model without residual higher in all cohorts (test)")


def claims_g(gs, grade):
    """단계 G 문단(IV-G 의 LGG 등급, IV-I, 논의)에 글로 고정해 쓴 주장."""
    base = [m for m in G.MAIN if m not in (F, N)]
    claim((G.best(gs, "block", 1.0) == "Ridge-2to1").all(), "3 seeds, block: Ridge 2→1 best in all cohorts")
    for r in (0.3, 0.5):
        p = G.pivot(gs, "mcar", r)
        claim(G.best(gs, "mcar", r).isin([F, N]).all(), f"3 seeds, MCAR {r}: a MOCHI variant best in all cohorts")
        claim((p[F] < p[base].min(1)).all(), f"3 seeds, MCAR {r}: MOCHI below every baseline in all cohorts")
    claim((G.best(gs, "mnar", 0.1) == "MIMIR").all(), "3 seeds, rank MNAR 0.1: MIMIR best in all cohorts")
    for mech in G.LODS:
        for r in (0.3, 0.5, 0.7):
            bb = G.best(gs, mech, r)
            claim((bb == F).sum() == 0, f"3 seeds, {mech} {r}: MOCHI best in no cohort")
            claim(bb.isin(G.RIDGE + ["OmicsNMF-official"]).sum() >= 7,
                  f"3 seeds, {mech} {r}: best is OmicsNMF or ridge in at least 7 cohorts")
            p = G.pivot(gs, mech, r)
            claim((p["OmicsNMF-tuned"] > p["OmicsNMF-official"]).all(), f"{mech} {r}: tuned OmicsNMF above default in all cohorts")
            if not (mech == "lod_soft" and r == 0.3) and not (mech == "lod_global" and r == 0.3):
                bt = G.best(gs, mech, r, G.MAIN_TUNED)
                claim(bt.isin(G.RIDGE).sum() >= 7, f"tuned, {mech} {r}: ridge best in at least 7 cohorts")
        claim(G.nbest(gs, mech, 0.9, [F]) >= 5, f"3 seeds, {mech} 0.9: MOCHI best in at least 5 cohorts")
    for r in (0.3, 0.5, 0.7):
        claim(G.best(gs, "lod", r, G.MAIN_TUNED).isin(G.RIDGE).all(), f"tuned, lod {r}: ridge best in all cohorts")
    for mech in ("block", "mcar", "mnar"):
        for r in ([1.0] if mech == "block" else G.RATES):
            claim((G.best(gs, mech, r) == G.best(gs, mech, r, G.MAIN_TUNED)).all(),
                  f"tuned, {mech} {r}: best method per cohort unchanged by tuning")
    p = G.pivot(gs, "block", 1.0)
    claim((p[G.TUNED].min(1) > p["Ridge-2to1"]).all(), "tuned, block: OmicsNMF and OmiTrans still behind Ridge 2→1 in all cohorts")
    claim((p["OmicsNMF-tuned"] < p["OmicsNMF-official"]).all(), "tuned, block: OmicsNMF improves in all cohorts")
    pm = G.pivot(gs, "mnar", 0.3)
    claim(pm["OmicsNMF-tuned"].mean() > pm["OmicsNMF-official"].mean(), "tuned, rank MNAR 0.3: OmicsNMF mean error rises")
    o = grade[(grade.method == "oracle") & (grade.imputed == "rna")].iloc[0]
    x = grade[(grade.imputed == "rna") & grade.base.isin(["Ridge-2to1", "MIMIR", F])]
    claim(((x.auc >= o.ci_lo) & (x.auc <= o.ci_hi)).all() and o.ci_lo > 0.5,
          "LGG grade: the three imputers are inside the oracle interval, whose lower bound is above 0.5")


def main():
    b, f = facts()
    gd, gps, gs = G.load()
    grade = G.load_grade()
    shutil.copy(FRAME, OUT)
    doc = Document(str(OUT))
    P = list(doc.paragraphs)       # 틀의 문단 번호로 접근한다 (아래에서 지워도 번호는 그대로)
    T = list(doc.tables)
    g, cell = f["blk"], f["cell"]
    n_coh = len(X.COHS)
    off = [X.U[c] for c in f["off"]]
    off_txt = "all eight cohorts" if len(off) == n_coh else ", ".join(off[:-1]) + " and " + off[-1]

    d_fm = g[F] - g["MIMIR"]
    d_nm = g[N] - g["MIMIR"]
    d_fr = g[F] - g["Ridge-2to1"]
    d_fn = g[F] - g[N]
    ridge_best = int(f["blk_best"].isin(["Ridge-2to1", "Ridge-1to1"]).sum())

    def diff(mech, rate, a, bb):
        p = cell.loc[(mech, rate)]
        return p[a] - p[bb]

    # ---------------- 머리말 메모
    set_text(P[2], "[이 문서의 표기: 모든 수치는 2026-12-27 기준 결과 파일(results/current, results/ext)에서 스크립트"
                   "(paper/final_ext/build_frame_docx.py)가 읽어 넣은 값. 추가 암종은 LGG, BLCA, HNSC, STAD, THCA 다섯 개. "
                   "노란 표시는 저자가 정해야 할 작성 메모. 본문 문장은 수치에 맞춘 초안이며 문구는 확정 전]", memo=True)
    q = add_after(P[2], "[모형 이름: 2026-12-20 결정에 따라 이 문서의 “MOCHI”는 저랭크 NMF 잔차를 포함한 모형(c3)이고, 틀에서 "
                    "MOCHI였던 모형(c2)은 “MOCHI w/o NMF residual”로 표기. 틀의 III-B 마지막 문장(잔차는 주 모형에서 끔)은 "
                    "이에 맞춰 고쳤음. 블록 결측에서는 잔차 없는 쪽이 여덟 암종 모두에서 같거나 낮으므로(Table II) 주 모형 선택은 "
                    "재확인 필요. c2를 주 모형으로 되돌리려면 ext_data.py의 FINAL, NORESID 두 줄을 바꾸고 본문 문장을 다시 써야 함]",
                  memo=True)
    add_after(q, "[단계 G 반영(2026-12-27): 본문의 모든 표와 그림에서 확률적 비교군(MIMIR, PIMMS, OmicsNMF, OmiTrans)의 "
                 "벤치마크 값은 학습 시드 세 개의 평균으로 바꿨음(Table II, III, 그림 2–4, 6과 본문 수치). 생물학 보존과 임상 "
                 "과제(Table VII, VIII)의 MIMIR는 한 번 실행한 값이고 표 주석에 적었음. OmicsNMF·OmiTrans는 본문 표에 저자 기본 "
                 "설정을 쓰고, 격자 탐색 후 값은 IV-I와 보충 표 S16에 실었음. 검출 한계형의 다른 정의 3종과 LGG 등급 과제도 "
                 "III-E, IV-G, IV-I, 보충 표 S15, S17에 넣었음]", memo=True)

    # ---------------- 초록
    a = P[5].text
    a = a.replace("On [ ] TCGA cohorts (BRCA, LUAD, KIRC, [C4], [C5], [C6]; protein, mRNA, methylation)",
                  "On eight TCGA cohorts (BRCA, LUAD, KIRC, LGG, BLCA, HNSC, STAD, THCA; protein, mRNA, methylation)")
    m3, m5 = diff("mcar", 0.3, F, "MIMIR"), diff("mcar", 0.5, F, "MIMIR")
    a = a.replace("eleven baselines, [ ].",
                  "eleven baselines, MOCHI had lower cell-wise error than every baseline at 30–50% missingness completely at "
                  f"random in every cohort (z-RMSE {rng(cell.loc[('mcar', 0.3)][F])} at 30%, {abs(m3.max()):.3f}–{abs(m3.min()):.3f} below the "
                  "strongest unified baseline) and at 30–90% rank-based missingness not at random in seven or eight of the eight "
                  "cohorts. Under a detection-limit mechanism it was best only at 10% and 90% missingness, and methods that "
                  "translate from the other layers (ridge regression or OmicsNMF) were best in between. For whole-layer translation ridge regression was best in all "
                  f"cohorts and MOCHI was {d_fr.min():.3f}–{d_fr.max():.3f} behind it. The NMF layer left block and "
                  "random-missingness accuracy unchanged and lowered error only when low values were preferentially missing.")
    set_text(P[5], a)
    set_text(P[6], "[초록 결과 문장은 수치에 맞춘 초안. JBHI 초록은 250단어 이내이고 약어, 수식, 인용을 쓸 수 없으므로 최종본에서 "
                   "NMF, TCGA, 암종 약어, z-RMSE를 풀어 써야 함]", memo=True)

    # ---------------- 서론
    set_text(P[12], P[12].text.replace("on [ ] TCGA cohorts", "on eight TCGA cohorts"))
    mn = [nbest(f, "mnar", r, [F]) for r in (0.3, 0.5, 0.7, 0.9)]
    set_text(P[14], P[14].text.replace("on [ ] cohorts", "on eight cohorts").replace(
        "in which [ ] (Section IV)",
        "in which MOCHI has lower cell-wise error than every baseline at 30–50% MCAR in all eight cohorts and the lowest "
        "error at 30–90% rank-based MNAR in "
        f"{min(mn)}–{max(mn)} of eight, ridge regression has the lowest block error in all eight, and cross-layer translators "
        "(ridge regression or OmicsNMF) have the lowest error at 30–70% detection-limit MNAR (Section IV)"))
    wt = f["w"][(f["w"].method == F) & (f["w"].split == "test")].groupby("cohort").wcorr.mean()
    set_text(P[15], P[15].text.replace(
        "held-out patients: [ ].",
        "held-out patients: the gain comes from cell-path attention, the NMF channel is accuracy-neutral for block and MCAR "
        "imputation and lowers error by 0.01–0.03 under both MNAR mechanisms, and predicted NMF coefficients correlate "
        f"{rng(wt, 2)} with the true coefficients on test patients."))
    set_text(P[17], "[기여 2, 3의 문장은 여덟 암종 결과에 맞춘 초안. 틀에 적혀 있던 기존 결론 중 “블록에서 MIMIR와 동률”은 잔차 없는 "
                    f"모형에는 맞지만(차이 {srng(d_nm)}) 잔차를 넣은 주 모형은 MIMIR보다 {srng(d_fm)} (LUAD만 낮음)이므로 "
                    "쓰지 않았음]", memo=True)

    # ---------------- 방법: 데이터
    t26 = P[26].text
    t26 = t26.replace("[ ] TCGA cohorts [13]", "Eight TCGA cohorts [13]")
    t26 = t26.replace("kidney renal clear-cell carcinoma (KIRC), [C4], [C5] and [C6].",
                      "kidney renal clear-cell carcinoma (KIRC), " + ", ".join(f"{NAMES[c]} ({X.U[c]})" for c in X.NEW[:-1])
                      + f" and {NAMES[X.NEW[-1]]} ({X.U[X.NEW[-1]]}). BRCA, LUAD and KIRC were used for model development; "
                      "the other five were added afterwards, chosen among cohorts with about 300 or more primary tumours in all "
                      "three assays to cover different tissue types, and were processed and modelled with the same procedure "
                      "and hyperparameters.")
    t26 = t26.replace("all [487] RPPA antibodies", "all 487 RPPA antibodies (the same panel in every cohort)")
    set_text(P[26], t26)
    drop(P[27])
    set_text(P[29], "Missing rates are the proportions of natively missing cells. Abbreviations: "
                    + "; ".join(f"{X.U[c]}, {NAMES[c]}" for c in X.COHS) + ".")
    drop(P[30])
    new_table(doc, T[0], X.table_cohorts(), pt=7.5)

    # ---------------- 방법: 모형, 학습, 비교군, 평가
    set_text(P[38], P[38].text.replace(
        "An optional low-rank residual γ(Ŵt − W̄t)Ht on the decoder output is off in the main model and is evaluated as the "
        "variant MOCHI + NMF residual.",
        "A low-rank residual γ(Ŵt − W̄t)Ht is added to the decoder output; the model without it is reported as "
        "MOCHI w/o NMF residual."))
    set_text(P[43], "[하이퍼파라미터는 추가 다섯 암종에 재조정 없이 그대로 적용했으므로 마지막 문장 유지. 학습 시간 기록(RTX A6000 1장, "
                    "다섯 암종 × 시드 3 합계): 사다리 c0–c2 1,787초, 잔차 모형 450초, 7-arm 제거실험 2,826초, 환자 수 곡선 1,176초 "
                    "(results/ext/logs/timing.tsv). 본문에 넣을지 결정 필요]", memo=True)
    set_text(P[45], P[45].text.replace("with the authors’ code and defaults ([ ])",
                                       f"with the authors’ code and defaults ({off_txt})").rstrip()
             + " MIMIR, PIMMS, OmicsNMF and OmiTrans are stochastic and, like MOCHI, were trained with three seeds; "
               "benchmark results are means over seeds. Because default settings may favour or handicap a baseline, "
               "OmicsNMF and OmiTrans were also tuned on the validation split (a nine-point grid over learning rate and "
               "loss weight, selected per cohort and translation pair; Section IV-I).")
    drop(P[46])
    set_text(P[48], P[48].text.replace(
        "(detection-limit MNAR; [ ])",
        "(detection-limit MNAR: for each feature, the lowest fraction r of its observed test-split values is masked, so the "
        "threshold is the feature-wise r-quantile; this rule is deterministic and has a single mask)").rstrip()
             + " As a sensitivity analysis, three other detection-limit rules were evaluated (Section IV-I): one threshold "
               "per layer, the r-quantile of all its observed cells on the original scale; feature-wise thresholds taken "
               "from the training split; and the feature-wise rule with Gaussian noise (SD 0.5 in z units) added to the "
               "values before ranking, with three mask seeds.")
    drop(P[49])
    set_text(P[50], "Accuracy. The primary metric is z-RMSE: RMSE on masked cells in z-scored space, on which mean imputation "
                    "scores about 1.0 under block and MCAR masking. For MOCHI and the four stochastic baselines we report "
                    "mean ± SD over three training seeds; the other baselines are deterministic.")
    set_text(P[51], "Component-level readout. With the target layer withheld, the agreement between predicted and true NMF "
                    "coefficients is measured by the Pearson correlation across test patients, averaged over the k components.")
    set_text(P[53], P[53].text.rstrip() + " Stage III+ versus I–II was available in seven cohorts (LGG has no stage "
                    "variable; histological grade G3 versus G2 was used instead); ER, HER2 and PAM50 subtype tasks exist for BRCA only.")
    drop(P[55])

    # ---------------- 결과
    drop(P[57])
    # A. 블록
    set_text(P[60], "Values with ± are mean ± SD over three training seeds (MOCHI, MIMIR, PIMMS, OmicsNMF, OmiTrans); the "
                    "other methods are deterministic. Lower is better; mean imputation scores about 1.0.")
    new_table(doc, T[1], X.table_block(b), pt=6.5, first_w=[1.25], bold_rows=[len(X.BLOCK_ROWS) - 1])
    set_text(P[61], f"Ridge regression has the lowest block error in {ridge_best} of {n_coh} cohorts (Table II, Fig. 2); "
                    f"Ridge 2→1 is {abs(d_fr.min()):.3f}–{abs(d_fr.max()):.3f} below MOCHI. Among the unified models, "
                    f"MIMIR is lower than MOCHI in {int((d_fm > 0).sum())} cohorts (difference {srng(d_fm)}), and MOCHI "
                    f"without the NMF residual is within {srng(d_nm)} of MIMIR. The residual does not help block translation: "
                    f"it changes the average error by {srng(d_fn)}, with the largest increase in LGG, where its seed SD is "
                    "also the largest. "
                    + (f"OmicsNMF and OmiTrans, run on {off_txt}, are behind ridge regression in every cohort "
                       f"(block average {rng(g.loc[f['off'], 'OmicsNMF-official'])} and "
                       f"{rng(g.loc[f['off'], 'OmiTrans-official'])})." if off else ""))
    set_picture(P[62], FIG / "fig2_block.png")
    set_text(P[63], "Fig. 2. Block-missing translation error per cohort, method and target layer (test z-RMSE). Markers show the "
                    "withheld layer; horizontal bars behind markers: SD over training seeds. Dashed line: mean imputation.")
    drop(P[64])
    # B. 칸
    set_text(P[67], "Values with ± are mean ± SD over training and mask seeds (training seeds only for detection-limit MNAR, "
                    "whose mask is deterministic); methods without ± are deterministic and their mask-seed SD is not shown. "
                    "Abbreviations: MCAR, missing completely at random; MNAR, missing not at random; "
                    "AE, autoencoder.")
    t3 = X.table_cell30(b)
    k = len(X.CELL_ROWS)
    new_table(doc, T[2], t3, pt=6.5, first_w=[0.75, 1.15], bold_rows=[k - 1, 2 * k - 1, 3 * k - 1])
    lod3 = cell.loc[("lod", 0.3)]
    lodgap = pd.concat([diff("lod", r, F, "Ridge-2to1") for r in (0.3, 0.5, 0.7)])
    txt = (f"Under MCAR, MOCHI is below MIMIR in all {n_coh} cohorts from 30% to 90% missingness "
           f"({srng(diff('mcar', 0.3, F, 'MIMIR'))} at 30%, {srng(diff('mcar', 0.5, F, 'MIMIR'))} at 50%) and a MOCHI variant "
           f"is the best method in every cohort at 30% and 50% (Table III, Fig. 3); the residual makes no difference here "
           f"({srng(diff('mcar', 0.3, F, N))} at 30%). At 10% MOCHI and MIMIR are within {srng(diff('mcar', 0.1, F, 'MIMIR'))} of "
           f"each other, and at 70–90% softImpute on the "
           f"concatenated matrix is best in all cohorts. Under rank-based MNAR, MIMIR is best at 10% in all cohorts and MOCHI "
           f"is best in {nbest(f, 'mnar', 0.3, [F])}, {nbest(f, 'mnar', 0.5, [F])}, {nbest(f, 'mnar', 0.7, [F])} and "
           f"{nbest(f, 'mnar', 0.9, [F])} of {n_coh} cohorts at 30%, 50%, 70% and 90%; this depends on the residual, without "
           f"which MOCHI is {srng(diff('mnar', 0.3, N, 'MIMIR'))} from MIMIR at 30%.")
    set_text(P[68], txt)
    add_after(P[68],
              f"Detection-limit MNAR changes the ranking (Fig. 4). Because every masked value lies in the lower tail of its "
              f"feature, errors are larger (mean imputation {rng(lod3['mean'])} at 30%). MOCHI is best at 10% in "
              f"{nbest(f, 'lod', 0.1, [F])} of {n_coh} cohorts and at 90% in {nbest(f, 'lod', 0.9, [F])}, but at 30%, 50% and "
              f"70% the best method is always one that predicts a layer from the other layers: OmicsNMF in "
              f"{nbest(f, 'lod', 0.3, ['OmicsNMF-official'])}, {nbest(f, 'lod', 0.5, ['OmicsNMF-official'])} and "
              f"{nbest(f, 'lod', 0.7, ['OmicsNMF-official'])} cohorts and ridge regression in "
              f"{nbest(f, 'lod', 0.3, RIDGE)}, {nbest(f, 'lod', 0.5, RIDGE)} and {nbest(f, 'lod', 0.7, RIDGE)}. "
              f"Ridge 2→1 is {lodgap.min():.3f}–{lodgap.max():.3f} below MOCHI over these rates, although both it and OmicsNMF are far "
              f"behind MOCHI under MCAR and rank-based MNAR (Table III). MOCHI and MIMIR are close throughout "
              f"({srng(diff('lod', 0.3, F, 'MIMIR'))} at 30%, {srng(diff('lod', 0.5, F, 'MIMIR'))} at 50%). The residual lowers "
              f"MOCHI's error at every rate in every cohort ({srng(diff('lod', 0.3, F, N))} at 30%). Per-layer values are in "
              "Supplementary Table S3.")
    set_picture(P[69], FIG / "fig3_cell_mcar_mnar.png")
    set_text(P[70], "Fig. 3. Cell-wise imputation error (test z-RMSE averaged over the three layers) versus missing rate under "
                    "MCAR (top two rows) and rank-based MNAR (bottom two rows). Error bars: SD over seeds. softImpute-concat "
                    "leaves the plotted range above 70% rank-based MNAR.")
    drop(P[71])
    set_picture(P[72], FIG / "fig4_cell_detection_limit.png")
    P[72].style = P[69].style
    drop(P[74])
    # C. 사다리
    tl, d1, d2 = X.table_ladder(X.load_ladder())
    new_table(doc, T[3], tl, pt=6.5, first_w=[1.3, 0.5])
    cr = X.load_ladder()
    w = cr.pivot_table(index=["cohort", "seed", "rate"], columns="stage", values="cell_avg")
    a1, a2 = w.c1 - w.c0, w.c2 - w.c1
    hi = a1.index.get_level_values("rate") >= 0.3
    set_text(P[78], f"Replacing the gated mean with cell-path attention lowers the MCAR error in {int((a1 < 0).sum())} of "
                    f"{len(a1)} paired comparisons (cohort × seed × rate) and in {int((a1[hi] < 0).sum())} of {int(hi.sum())} "
                    f"at 30% missingness or more, by up to {abs(d1.min()):.4f} (Table IV). Adding content tokens has no "
                    f"consistent effect: {int((a2 < 0).sum())} of {len(a2)} comparisons improve and the cohort means range "
                    f"from {srng(d2, 4)}. Cross-omics fusion itself (MOCHI versus its AE-only path, Table III) contributes "
                    f"{srng(diff('mcar', 0.3, F, F + ':AE-only'))} under MCAR, {srng(diff('mnar', 0.3, F, F + ':AE-only'))} "
                    f"under rank-based MNAR and {srng(diff('lod', 0.3, F, F + ':AE-only'))} under detection-limit MNAR at 30%.")
    # D. NMF 채널
    ctl = X.load_ctl()
    new_table(doc, T[4], X.table_ablation(ctl), pt=6.5, first_w=[1.0, 0.75])
    c7 = ctl[ctl.method.isin(X.ARMS)]
    blk = c7[(c7.mechanism == "block") & (c7.modality == c7.missing)].groupby(["cohort", "method"]).z_rmse.mean().unstack()

    def arm(mech):
        x = c7[(c7.mechanism == mech) & (c7.modality == "avg") & np.isclose(c7.rate, 0.3)]
        return x.groupby(["cohort", "method"]).z_rmse.mean().unstack()
    am, al, ac = arm("mnar"), arm("lod"), arm("mcar")
    set_text(P[81], P[81].text.rstrip() + " Detection-limit MNAR uses its single deterministic mask.")
    set_text(P[82], f"In block translation the seven arms differ by at most {(blk.max(1) - blk.min(1)).max():.3f} within a "
                    f"cohort, so neither the coefficient-head loss, the output-space regulariser nor the component tokens "
                    f"affects block accuracy (Table V). The low-rank residual is the only channel with an effect, and only when "
                    f"low values are preferentially missing: relative to ctl_base it changes the 30% error by "
                    f"{srng(ac.resid - ac.ctl_base)} under MCAR, {srng(am.resid - am.ctl_base)} under rank-based MNAR and "
                    f"{srng(al.resid - al.ctl_base)} under detection-limit MNAR, in all {n_coh} cohorts for both MNAR "
                    "mechanisms. The gain is in the RNA and methylation layers; for protein the residual is neutral under "
                    "rank-based MNAR and slightly harmful under detection-limit MNAR (Supplementary Tables S3, S5).")
    wc = f["w"]
    new_table(doc, T[5], X.table_wcorr(wc), pt=8.5)
    wtest = wc[(wc.method == F) & (wc.split == "test")]
    wtrain = wc[(wc.method == F) & (wc.split == "train")]
    lay = wtest.groupby("modality").wcorr.mean()
    set_text(P[84], "Values are mean ± SD over three training seeds; the target layer is withheld and k = 20 components are averaged.")
    set_text(P[85], f"On test patients the predicted coefficients correlate {rng(wtest.groupby('cohort').wcorr.mean(), 2)} with "
                    f"the true ones (cohort averages; Table VI), compared with "
                    f"{rng(wtrain.groupby('cohort').wcorr.mean(), 2)} on the training patients of the same models. Agreement "
                    f"is higher for methylation ({lay['methyl']:.2f}) and RNA ({lay['rna']:.2f}) than for protein "
                    f"({lay['protein']:.2f}), which is also the hardest layer to translate. The model without the residual scores higher "
                    f"on this readout ({rng(wc[(wc.method == N) & (wc.split == 'test')].groupby('cohort').wcorr.mean(), 2)}; "
                    "Supplementary Table S13).")
    add_after(P[85], "[SAC 원고의 0.74–0.83은 학습 배치(층 탈락, 칸 가림 포함)에서 잰 값이라 위의 학습 분할 값과 조건이 다름. "
                     "검사 분할 값이 뚜렷이 낮으므로 “성분 수준 해석” 주장은 이 수치에 맞춰 낮춰 써야 함]", memo=True)
    # E. 학습 환자 수
    set_picture(P[87], FIG / "fig5_nsweep.png", width=3.5)
    set_text(P[88], "Fig. 5. Block translation error of the block-path model (test, average over the three targets) versus the "
                    "number of training patients, by cohort. Error bars: SD over three training seeds.")
    ns = {}
    for c in X.COHS:
        d = pd.read_csv(X.root(c) / f"final_nsweep_{c}" / "eval_summary.tsv", sep="\t")
        ns[c] = d[(d.mechanism == "block") & (d.modality == d.missing)].groupby("method").z_rmse.mean()
    ns = pd.DataFrame(ns).T
    set_text(P[89], f"Block error falls monotonically with training-set size in all {n_coh} cohorts (Fig. 5): from "
                    f"{rng(ns.n100)} with 100 patients to {rng(ns.full)} with the full training set, a drop of "
                    f"{rng(ns.n100 - ns.full)}, and no cohort has reached a plateau. Across cohorts the ranking of methods does "
                    f"not depend on cohort size (Fig. 6): Ridge 2→1 is the lowest and MOCHI the highest of the three in "
                    f"{int(((g['Ridge-2to1'] <= g['MIMIR']) & (g['MIMIR'] <= g[F])).sum())} of {n_coh} cohorts, and the level of "
                    "error is set by the cohort rather than by its size (LGG and THCA are the easiest, HNSC the hardest).")
    set_picture(P[90], FIG / "fig6_size_vs_error.png", width=3.5)
    P[90].style = P[87].style
    set_text(P[91], "Fig. 6. Block translation error at the full training set for Ridge 2→1, MIMIR and MOCHI, with cohorts ordered "
                    "by the number of training patients.")
    drop(P[92])
    # F. 생물학
    tb, amp = X.table_biology()
    new_table(doc, T[6], tb, pt=6.5, first_w=[1.05, 1.2])
    ag = X._seedmean(amp, ["cohort"], "pathway_r").pivot(index="cohort", columns="method", values="pathway_r").reindex(X.COHS)
    sg = X._seedmean(amp, ["cohort"], "pathway_sd_ratio").pivot(index="cohort", columns="method",
                                                              values="pathway_sd_ratio").reindex(X.COHS)
    set_text(P[95], "MOCHI rows are means over three seeds; MIMIR is from one training run and Ridge 2→1 is deterministic. "
                    "An SD ratio of 1 means that the imputed pathway scores have the same "
                    "spread as the true scores. Abbreviations: ARI, adjusted Rand index; SD, standard deviation.")
    set_text(P[96], f"Pathway-score ordering is preserved best by MIMIR or Ridge 2→1: MOCHI's Spearman correlation is below "
                    f"MIMIR's in {int((ag[F] < ag['MIMIR']).sum())} of {n_coh} cohorts ({srng(ag[F] - ag['MIMIR'])}) (Table VII). "
                    f"The residual has the opposite effect on amplitude: it raises the pathway SD ratio from {rng(sg[N])} to "
                    f"{rng(sg[F])}, above MIMIR in {int((sg[F] > sg['MIMIR']).sum())} cohorts, so imputed pathway scores are "
                    "less shrunk towards the mean but slightly less well ordered. Cluster agreement is low for every method "
                    "outside BRCA and does not separate them.")
    # G. 임상
    tc = X.table_clinical()
    gr = grade[grade.imputed == "rna"].groupby("base").auc.mean()
    lgg = tc.index[(tc.Cohort == "LGG") & (tc.Task == "no stage variable")]
    assert len(lgg) == 1, "Table VIII 의 LGG 병기 자리 행을 찾지 못함"
    tc.loc[lgg[0], "Task"] = f"Grade G3 ({int(grade.n_pos.iloc[0])}/{int(grade.n_eval.iloc[0])})"
    for key, lab in X.CLIN_COLS:
        tc.loc[lgg[0], lab] = f"{gr[key]:.3f}"
    new_table(doc, T[7], tc, pt=7.5, first_w=[0.6, 0.55, 1.75])
    set_text(P[99], "Oracle, measured RNA block. MOCHI values are means over three seeds; MIMIR is from one training run. "
                    "Task labels give positives/evaluated "
                    "patients or the number of events. The LGG classification task is histological grade (G3 versus G2) "
                    "because LGG has no stage variable. Abbreviations: AUROC, area under the receiver operating characteristic "
                    "curve; ER, estrogen receptor; HER2, human epidermal growth factor receptor 2.")
    set_text(P[100], "Classifiers and survival models applied to an imputed RNA block perform close to those applied to the "
                     "measured block, and the three cross-omics imputers are not separable on these tasks (Table VIII): AUROC "
                     "differences between Ridge 2→1, MIMIR and MOCHI are within the bootstrap intervals of single methods "
                     "(Supplementary Table S9). Several stage tasks are weak even with measured data (LUAD, HNSC, STAD), and "
                     "survival in THCA rests on nine events, so these rows carry little information. "
                     f"In LGG, where grade replaces stage, AUROC with an imputed RNA block is {gr['Ridge-2to1']:.3f} (Ridge 2→1), "
                     f"{gr['MIMIR']:.3f} (MIMIR) and {gr[F]:.3f} (MOCHI) against {gr['oracle']:.3f} with measured RNA, all inside "
                     "the bootstrap interval of the measured-data value (Supplementary Table S17).")
    # H. 감사
    lk = pd.read_csv(X.EXT / "mimir_fixed" / "leak_check.tsv", sep="\t")
    set_text(P[102], "Passing positional index ranges to the official MIMIR loader, which sorts sample identifiers internally, "
                     "placed 61 of 96 BRCA test patients in MIMIR's phase-2 training set and lowered its apparent error "
                     "(Supplementary Table S11). All MIMIR results here use identifier-based splits. For the five added cohorts "
                     "we verified in code that the phase-2 training identifiers equal the training split and share no patient "
                     f"with the validation or test split; the positional rule would have included "
                     f"{lk.old_rule_train_x_test.min()}–{lk.old_rule_train_x_test.max()} test patients per cohort.")

    # I. 민감도 분석 (단계 G)
    sh = G.seed_shift(gps).set_index("Method")
    m3s = G.pivot(gs, "mcar", 0.3)
    h2 = next(x.style for x in P if x.style.name == "Heading 2")       # 이름으로는 찾지 못해 스타일 객체를 넘긴다
    q = add_after(P[102], "I. Sensitivity analyses", style=h2)
    mimir30 = diff("mcar", 0.3, F, "MIMIR").reindex(X.COHS)      # IV-B 와 같은 값(요약 파일)을 쓴다
    x30 = gs[(gs.mechanism == "mcar") & np.isclose(gs.rate, 0.3) & (gs.modality == "avg") & gs.method.isin([F, "MIMIR"])]
    sd30 = x30.pivot(index="cohort", columns="method", values="sd").reindex(X.COHS).max(axis=1)
    ratio30 = mimir30.abs() / sd30
    bsd = X.block_avg(b).pivot(index="cohort", columns="method", values="sd").reindex(X.COHS)
    k_blk = int((d_fm.abs() <= bsd[F]).sum())
    claim(ratio30.min() > 2, f"MCAR 30%: |MOCHI − MIMIR| is more than twice the larger seed SD in every cohort (min ratio {ratio30.min():.2f})")
    q = add_after(q,
                  "Seed variability of the baselines. Over all cohorts, mechanisms and missing rates, the SD of the "
                  "layer-average error across the three training seeds has a median of "
                  f"{sh.loc['MIMIR', 'Median seed SD']:.3f} for MIMIR, {sh.loc['PIMMS-DAE', 'Median seed SD']:.3f} for PIMMS, "
                  f"{sh.loc['OmiTrans', 'Median seed SD']:.3f} for OmiTrans and {sh.loc['OmicsNMF', 'Median seed SD']:.3f} for "
                  f"OmicsNMF, and a single run differs from the three-seed mean by at most {sh.loc['MIMIR', 'Max |shift|']:.3f}, "
                  f"{sh.loc['PIMMS-DAE', 'Max |shift|']:.3f}, {sh.loc['OmiTrans', 'Max |shift|']:.3f} and "
                  f"{sh.loc['OmicsNMF', 'Max |shift|']:.3f} (Supplementary Table S14). At 30% MCAR the difference between "
                  f"MOCHI and MIMIR ({srng(mimir30)} across cohorts) is {ratio30.min():.1f} to {ratio30.max():.1f} times the "
                  "larger seed SD of the two models in the same cohort. In block translation this is not the case: "
                  f"the difference ({srng(d_fm)}) is within one "
                  f"seed SD of MOCHI in {k_blk} of {n_coh} cohorts, so the order of the two unified models under block "
                  "missingness is not resolved in those cohorts.", style=P[102].style)
    # 암종을 짝으로 한 검정 (MOCHI − MIMIR, n = 8). 문장에 고정한 구분은 아래 claim 으로 확인한다.
    pt = G.paired_raw(gs).set_index(["model", "mechanism", "rate"])
    pf = pt.loc[F]
    sig = pf[pf.p_t_holm < 0.05]
    low = [("mcar", r) for r in (0.3, 0.5, 0.7, 0.9)] + [("mnar", r) for r in (0.3, 0.5, 0.7, 0.9)] + [("lod", 0.1)]
    high = [("mnar", 0.1), ("lod", 0.5), ("lod", 0.7)]
    nsig = [("mcar", 0.1), ("lod", 0.3), ("lod", 0.9)]
    claim(set(sig.index) == set(low + high), "paired tests: Holm-significant conditions are the twelve named in the text")
    claim((pf.loc[low, "n_lower"] == n_coh).all() and (pf.loc[low, "diff"] < 0).all(), "paired tests: MOCHI lower in all cohorts in the nine 'lower' conditions")
    claim((pf.loc[high, "n_lower"] == 0).all(), "paired tests: MOCHI higher in all cohorts in the three 'higher' conditions")
    claim(np.allclose(pf.loc[low + high, "p_w"], 2 / 2 ** n_coh), "paired tests: Wilcoxon p at its floor wherever all cohorts agree in sign")
    claim(pf.loc[nsig, "p_t"].min() > 0.05, "paired tests: the three non-significant conditions have unadjusted p > 0.05")
    pb, nb_ = pf.loc[("block", 1.0)], pt.loc[(N, "block", 1.0)]
    claim(pb.p_t < 0.05 <= pb.p_t_holm and nb_.p_t > 0.05, "paired tests, block: MOCHI p < 0.05 unadjusted only; model without residual not significant")

    def rng_(keys):
        v = pf.loc[keys, "diff"]
        return f"{X.sgn(v.max(), 3)} to {X.sgn(v.min(), 3)}" if v.max() < 0 else f"{X.sgn(v.min(), 3)} to {X.sgn(v.max(), 3)}"
    q = add_after(q,
                  f"Paired tests across cohorts. We took the cohort as the unit (n = {n_coh}), paired the three-seed mean "
                  "layer-average errors of MOCHI and MIMIR by cohort, and tested the difference with a two-sided paired "
                  "t-test, adjusting by Holm's method over the 16 combinations of mechanism and missing rate "
                  "(Supplementary Table S18). MOCHI is lower than MIMIR in all cohorts under MCAR at 30–90% (mean difference "
                  f"{rng_(low[:4])}), under rank-based MNAR at 30–90% ({rng_(low[4:8])}) and under detection-limit MNAR at 10% "
                  f"({X.sgn(pf.loc[('lod', 0.1), 'diff'], 3)}), and higher in all cohorts under rank-based MNAR at 10% "
                  f"({X.sgn(pf.loc[('mnar', 0.1), 'diff'], 3)}) and detection-limit MNAR at 50% and 70% "
                  f"({X.sgn(pf.loc[('lod', 0.5), 'diff'], 3)} and {X.sgn(pf.loc[('lod', 0.7), 'diff'], 3)}); these twelve "
                  f"differences remain significant after adjustment (adjusted p ≤ {sig.p_t_holm.max():.3f}). The differences at "
                  "10% MCAR and at 30% and 90% detection-limit MNAR are not significant (unadjusted p ≥ "
                  f"{pf.loc[nsig, 'p_t'].min():.3f}). Under block missingness MOCHI is higher than MIMIR by {pb['diff']:.3f} "
                  f"(95% CI {pb.lo:.3f} to {pb.hi:.3f}; p = {pb.p_t:.3f} unadjusted, {pb.p_t_holm:.3f} adjusted), and the model "
                  f"without the NMF residual does not differ from MIMIR ({X.sgn(nb_['diff'], 3)}, p = {nb_.p_t:.3f}). The exact "
                  f"Wilcoxon signed-rank test agrees in direction, but with {n_coh} cohorts its smallest attainable two-sided "
                  f"p is {2 / 2 ** n_coh:.3f}, the value it takes in each of the twelve conditions, so it cannot pass the same "
                  "adjustment.", style=P[102].style)
    alt = G.LODS[1:]
    gap = G.lod_gap(gs).set_index(["Definition", "Missing rate"])["Mean difference"]
    g50 = pd.Series([gap[(G.MECH[m], "50%")] for m in G.LODS])
    n10 = [G.nbest(gs, m, 0.1, [F]) for m in G.LODS]
    n90 = [G.nbest(gs, m, 0.9, [F]) for m in G.LODS]
    soft30 = G.pivot(gs, "lod_soft", 0.3)
    q = add_after(q,
                  "Definition of the detection limit. The reversal does not depend on how the limit is defined. Under the "
                  "three alternative rules (one threshold per layer, thresholds from the training split, noisy boundary) "
                  "MOCHI is again the best method in no cohort at 30%, 50% and 70% missingness, and the best method is "
                  "OmicsNMF or ridge regression in at least seven of the eight cohorts in every case (Supplementary Table S15). "
                  "Averaged over cohorts, MOCHI is "
                  f"{g50.min():.3f}–{g50.max():.3f} above Ridge 2→1 at 50% under the four rules. The noisy boundary narrows "
                  f"the gap at 30% to {gap[(G.MECH['lod_soft'], '30%')]:.3f}, with MOCHI lower than Ridge 2→1 in "
                  f"{int((soft30[F] < soft30['Ridge-2to1']).sum())} of {n_coh} cohorts. At 90% MOCHI is best in "
                  f"{min(n90)}–{max(n90)} cohorts under every rule. At 10% the result depends on the rule: MOCHI is best in "
                  f"{n10[0]} cohorts under the main rule, {n10[1]} with a layer-wide threshold (MIMIR in "
                  f"{G.nbest(gs, 'lod_global', 0.1, ['MIMIR'])}), {n10[2]} with training-split thresholds and {n10[3]} with "
                  "the noisy boundary.")
    se = G.selection()
    vg = (se.val_z_rmse - se.val_default_point).groupby(se.method).mean()

    def m8(mech, rate, m):
        return G.pivot(gs, mech, rate)[m].mean()
    q = add_after(q,
                  "Tuned OmicsNMF and OmiTrans. The search lowers the validation z-RMSE of OmicsNMF by "
                  f"{abs(vg['omicsnmf']):.3f} and of OmiTrans by {abs(vg['omitrans']):.3f} on average, relative to the default "
                  "point of the grid. On the test split, tuning improves OmicsNMF under block missingness (mean of the eight "
                  f"cohorts {m8('block', 1.0, 'OmicsNMF-official'):.3f} to {m8('block', 1.0, 'OmicsNMF-tuned'):.3f}) and 30% MCAR "
                  f"({m8('mcar', 0.3, 'OmicsNMF-official'):.3f} to {m8('mcar', 0.3, 'OmicsNMF-tuned'):.3f}) and leaves OmiTrans "
                  f"almost unchanged ({m8('block', 1.0, 'OmiTrans-official'):.3f} to {m8('block', 1.0, 'OmiTrans-tuned'):.3f} for "
                  f"block); both stay behind Ridge 2→1 ({m8('block', 1.0, 'Ridge-2to1'):.3f}) in every cohort. Under the two "
                  "MNAR mechanisms the tuned OmicsNMF is less accurate than the default one: "
                  f"{m8('mnar', 0.3, 'OmicsNMF-official'):.3f} to {m8('mnar', 0.3, 'OmicsNMF-tuned'):.3f} at 30% rank-based MNAR, and "
                  f"{m8('lod', 0.3, 'OmicsNMF-official'):.3f} to {m8('lod', 0.3, 'OmicsNMF-tuned'):.3f}, "
                  f"{m8('lod', 0.5, 'OmicsNMF-official'):.3f} to {m8('lod', 0.5, 'OmicsNMF-tuned'):.3f} and "
                  f"{m8('lod', 0.7, 'OmicsNMF-official'):.3f} to {m8('lod', 0.7, 'OmicsNMF-tuned'):.3f} at 30%, 50% and 70% "
                  "detection-limit MNAR, higher in every cohort. With the tuned versions as baselines, ridge regression is the "
                  f"best method at 30–70% detection-limit MNAR in all {n_coh} cohorts, and the best method under block, MCAR "
                  "and rank-based MNAR is the same as before in every cohort (Supplementary Table S16).")
    add_after(q, "[IV-I는 단계 G 결과로 새로 쓴 초안. 탐색 후 OmicsNMF가 검증 오차는 낮아졌는데 MNAR 두 기전에서 오차가 오른 이유는 "
                 "확인하지 않았음(예측값의 치우침을 재지 않음). 격자는 방법당 9점, 선택은 검증 z-RMSE 기준이며 MNAR 조건으로 "
                 "선택하지 않았음. 확률적 경계의 잡음 크기 0.5는 실행 전에 정한 값 하나]", memo=True)

    ntr = X.table_cohorts()["N train"].astype(int)
    # ---------------- 논의, 결론
    set_text(P[104],
             "Generalisation. The conclusions drawn on the three development cohorts held on five cohorts that played no part "
             "in model design or tuning: MOCHI is the most accurate cell-wise imputer at moderate MCAR rates and, with the NMF "
             "residual, at 30–90% rank-based MNAR; ridge regression remains the best block translator; and softImpute on the "
             "concatenated matrix takes over at 70% MCAR and above. One earlier statement needs qualifying for the final "
             f"model: in block translation MOCHI is behind MIMIR in {int((d_fm > 0).sum())} of {n_coh} cohorts rather than "
             f"tied with it, although the difference is within one seed SD of MOCHI in {k_blk} cohorts (Section IV-I).")
    q = add_after(P[104],
                  "Dependence on the missingness mechanism. The detection-limit experiment shows that a result obtained with "
                  "one MNAR simulation should not be generalised. When all values below a feature-wise threshold are removed, "
                  "the observed part of a layer contains no low values for that feature, methods that rely on the layer's own "
                  "cells lose their advantage at 30–70% missingness, and methods that translate from the other layers are "
                  "best. The reversal appeared under all four definitions of the detection limit. At default settings the "
                  "best method is often OmicsNMF, which is among the weakest methods under MCAR and block missingness; "
                  "after OmicsNMF is tuned on validation error its error under this mechanism rises, and ridge regression is "
                  "best in every cohort (Section IV-I). "
                  "We did not test the cause of this reversal directly.")
    q = add_after(q, f"Block translation and sample size. With {ntr.min()}–{ntr.max()} training patients a linear map from two layers is not "
                     "beaten by any deep model, and the learning curves have not flattened, so the comparison may change in "
                     "larger cohorts; within the range available here the ranking did not depend on cohort size.")
    q = add_after(q, "Role of the NMF layer. The component tokens, the coefficient-head loss and the output regulariser are "
                     "accuracy-neutral. The low-rank residual is useful only under MNAR and only for RNA and methylation, costs "
                     "a little block accuracy and pathway ordering, and restores pathway amplitude. Predicted coefficients agree "
                     "only moderately with the true ones on held-out patients, so the component-level readout should be read "
                     "as a coarse summary.")
    q = add_after(q, "Practical guidance. For a missing layer, ridge regression is the first choice. For scattered missing cells "
                     "at up to about 50% a unified model is preferable, and above 70% random missingness a low-rank matrix "
                     "completion of the concatenated layers. If low values are suspected to be censored, a cross-layer "
                     "regression should be evaluated alongside.")
    q = add_after(q, "Limitations. All cohorts are TCGA tumours with the same three assays and feature panels; both MNAR "
                     "mechanisms are simulations and the noisy-boundary rule was run with one preset noise level; three "
                     "training seeds give only a coarse estimate of seed variability; the biological and clinical "
                     "analyses use one MIMIR run; "
                     + ("" if len(off) == n_coh else f"OmicsNMF and OmiTrans were run on {off_txt} only; ")
                     + "clinical tasks are small and several are uninformative.")
    add_after(q, "[논의는 결과 수치에 맞춘 초안. 검출 한계형에서 Ridge가 앞서는 이유는 확인하지 않은 해석이므로 단정하지 않았음. "
                 "틀에 있던 SAC 한계점 네 가지(암종 수, MNAR 기전 1종, OmicsNMF·OmiTrans의 BRCA 한정, 계수 예측 상관의 학습 배치 평가)는 "
                 "이번 실험으로 해소되어 한계점에서 뺐음. "
                 "비교군 시드 1개 한계는 단계 G(시드 3개)를 본문 표에 반영해 뺐음]", memo=True)
    set_text(P[106],
             "MOCHI handles block and cell-wise missingness in one network and, across eight TCGA cohorts, is the most accurate "
             "method for cell-wise imputation at moderate MCAR rates and under rank-based MNAR, but not for block translation, "
             "where ridge regression is best, nor under detection-limit MNAR at 30–70% missingness. Its NMF layer does not "
             "change accuracy except through a low-rank residual that helps when low values are preferentially missing. "
             "Benchmarks of multi-omics imputers should therefore include linear cross-layer baselines, more than one MNAR "
             "mechanism, and identifier-based checks of data splits.")

    # ---------------- 보충자료 목록
    S = pd.DataFrame([
        ["Table S1", "Candidate TCGA cohorts", "results/ext/cohort_survey/cohort_survey_gdc.tsv"],
        ["Table S2", "Block-missing error by target layer", "xlsx T1_block_zRMSE, E5_official_block"],
        ["Table S3", "Cell-wise error by missing rate, mechanism and layer", "xlsx T2_cell30_zRMSE, T3_cell_rate_curve, E1_LOD_rate_curve, E2_LOD_by_layer"],
        ["Table S4", "Contribution of cross-omics fusion", "xlsx T5_fusion_contribution"],
        ["Table S5", "NMF-channel ablation with seed SD", "xlsx T7_nmf_ablation_block, T7b_nmf_ablation_cell30, E3_ablation_3mech"],
        ["Table S6", "Biological preservation, all layers", "xlsx T8_nmf_ablation_biology, T10_biology_amplitude, T11_biology_full"],
        ["Table S7", "Validation-split check of the NMF residual", "xlsx T14_val_residual"],
        ["Table S8", "Block error versus number of training patients", "xlsx T9_nsweep"],
        ["Table S9", "Downstream AUROC for all imputed layers", "xlsx T12_downstream_AUROC"],
        ["Table S10", "Survival C-index for all imputed layers", "xlsx T13_survival_Cindex"],
        ["Table S11", "MIMIR before and after the split fix", "xlsx S_MIMIR_leak; results/ext/mimir_fixed/leak_check.tsv"],
        ["Table S12", "Error on the original scale", "xlsx T4_block_raw_metrics"],
        ["Table S13", "Coefficient agreement by model, split and layer", "xlsx E4_wcorr_summary, E4b_wcorr_by_seed"],
        ["Table S14", "Seed variability of the stochastic baselines", "xlsx G1_baseline_seeds, G1_seed_shift, G1_best_3seed"],
        ["Table S15", "Detection-limit MNAR under four definitions", "xlsx G2_lod_definitions_best, G2_lod_definitions_mean8, G2_lod_MOCHI_vs_Ridge, G2_lod_masked_fraction"],
        ["Table S16", "OmicsNMF and OmiTrans after hyperparameter search", "xlsx G3_tuning_selection, G3_tuned_vs_default, G3_best_tuned"],
        ["Table S17", "LGG histological grade task, all imputed layers", "xlsx G4_LGG_grade"],
        ["Table S18", "Paired tests across cohorts, MOCHI against MIMIR", "xlsx G5_paired_MOCHI_vs_MIMIR"],
    ], columns=["Table", "Title", "Source"])
    new_table(doc, T[8], S, pt=7.5, first_w=[0.7, 2.6])
    set_text(P[108], "[보충자료도 14쪽 한도에 포함되므로 일부는 저장소 공개 자료로 돌려야 할 수 있음. JBHI 규정 확인 필요. "
                     "Source 열의 xlsx는 paper/final_ext/MOCHI_results_tables_ext.xlsx의 시트 이름. 칸 사다리 그림(figS_cell_ladder)은 "
                     "paper/final_ext/figures에 있음]", memo=True)
    claims(b, f, ctl, ns)
    claims_g(gs, grade)
    bad = [t for ok, t in CHECKS if not ok]
    print(f"claim checks: {len(CHECKS) - len(bad)} of {len(CHECKS)} hold")
    for t in bad:
        print("  DOES NOT HOLD:", t)
    doc.save(str(OUT))
    print("saved", OUT)


if __name__ == "__main__":
    main()
