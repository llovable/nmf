#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paper/final_ext/EXT_REPORT.md 를 결과 파일에서 만든다. 보고서의 수치는 전부 여기서 읽어 넣는다.

실행:  python paper/final_ext/build_report.py
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_data as X  # noqa: E402
from build_tables_ext import to_md  # noqa: E402

F, N = X.FINAL, X.NORESID
COHS, U = X.COHS, X.U
ROOT = X.ROOT
OK, NO, NA = "유지", "유지 안 됨", "판단 불가"


def sh(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def s3(v):
    return ("+" if v >= 0 else "−") + f"{abs(v):.3f}"


def wide(df, d=3):
    """index = 행 이름, columns = 암종(소문자) → 암종 대문자 열의 표."""
    t = df.reindex(columns=[c for c in COHS if c in df.columns])
    t = t.apply(lambda col: col.map(lambda v: "–" if pd.isna(v) else (f"{v:.{d}f}" if isinstance(v, (float, np.floating)) else v)))
    t.columns = [U[c] for c in t.columns]
    return t.reset_index()


def verdicts(b, ctl, cr, ns, w):
    """기존 결론마다 암종별 판정. 기준은 표의 '판정 기준' 열에 그대로 적는다."""
    g = X.block_avg(b).pivot(index="cohort", columns="method", values="m")
    main = ["mean", "KNN", "softImpute", "softImpute-concat", "Ridge-1to1", "Ridge-2to1", "TOBMI-2to1", "PIMMS-DAE",
            "OmicsNMF-official", "OmiTrans-official", "MIMIR", N, F]
    cell = b[(b.missing == "cell") & (b.modality == "avg") & b.method.isin(main)].pivot_table(
        index=["mechanism", "rate", "cohort"], columns="method", values="z_rmse")
    base = [m for m in main if m not in (N, F)]
    rows = []

    def add(name, crit, fn):
        row = {"기존 결론": name, "판정 기준": crit}
        for c in COHS:
            try:
                v = fn(c)
            except KeyError:
                v = None
            row[U[c]] = NA if v is None else (OK if v else NO)
        rows.append(row)

    def best(mech, r, c):
        return cell.loc[(mech, r, c)].dropna().idxmin()

    add("블록: Ridge가 가장 정확", "층 평균 z-RMSE 최저 방법이 Ridge 1→1 또는 2→1",
        lambda c: g.loc[c, [m for m in main if m in g]].dropna().idxmin() in ("Ridge-1to1", "Ridge-2to1"))
    add("블록: MOCHI(잔차 없음)와 MIMIR가 동률", "|차이| ≤ 0.010", lambda c: abs(g.loc[c, N] - g.loc[c, "MIMIR"]) <= 0.010)
    add("블록: MOCHI(잔차 포함, 최종 모형)와 MIMIR가 동률", "|차이| ≤ 0.010", lambda c: abs(g.loc[c, F] - g.loc[c, "MIMIR"]) <= 0.010)
    add("MCAR 30%·50%: MOCHI가 모든 비교군보다 낮음", "두 결측률 모두에서 최종 모형 < 비교군 최저",
        lambda c: all(cell.loc[(m, r, c), F] < cell.loc[(m, r, c), base].min() for m in ["mcar"] for r in (0.3, 0.5)))
    add("MCAR 70%·90%: softImpute-concat이 최저", "두 결측률 모두에서 최저",
        lambda c: all(best("mcar", r, c) == "softImpute-concat" for r in (0.7, 0.9)))
    add("순위 MNAR 10%: MIMIR가 최저", "최저 방법이 MIMIR", lambda c: best("mnar", 0.1, c) == "MIMIR")
    add("순위 MNAR 30–90%: MOCHI(잔차 포함)가 최저", "네 결측률 모두에서 최저",
        lambda c: all(best("mnar", r, c) == F for r in (0.3, 0.5, 0.7, 0.9)))
    lw = cr.pivot_table(index=["cohort", "rate"], columns="stage", values="cell_avg")
    add("칸 경로 주의(c1)가 평균 융합(c0)보다 낮음 (MCAR ≥30%)", "결측률 0.3–0.9 모두에서 시드 평균 c1 < c0",
        lambda c: bool((lw.loc[c].loc[0.3:, "c1"] < lw.loc[c].loc[0.3:, "c0"]).all()))
    add("내용 토큰(c2)의 추가 이득은 일관되지 않음", "결측률 다섯 개의 시드 평균 c2 − c1 부호가 섞여 있거나 |평균| < 0.003",
        lambda c: bool(abs((lw.loc[c, "c2"] - lw.loc[c, "c1"]).mean()) < 0.003
                       or len(set(np.sign(lw.loc[c, "c2"] - lw.loc[c, "c1"]))) > 1))
    c7 = ctl[ctl.method.isin(X.ARMS)]
    blk = c7[(c7.mechanism == "block") & (c7.modality == c7.missing)].groupby(["cohort", "method"]).z_rmse.mean().unstack()
    add("NMF 채널은 블록 정확도에 중립", "7-arm의 블록 평균 최대 − 최소 ≤ 0.010", lambda c: (blk.loc[c].max() - blk.loc[c].min()) <= 0.010)

    def arm(mech):
        x = c7[(c7.mechanism == mech) & np.isclose(c7.rate, 0.3)]
        x = x.groupby(["cohort", "modality", "method"]).z_rmse.mean().unstack()
        return (x.resid - x.ctl_base).unstack()
    dm, dc = arm("mnar"), arm("mcar")
    add("NMF 잔차의 이득은 MNAR에만 있음 (검사 분할, 30%)", "순위 MNAR에서 resid − ctl_base < −0.005 이고 MCAR에서 |차이| ≤ 0.005",
        lambda c: dm.loc[c, "avg"] < -0.005 and abs(dc.loc[c, "avg"]) <= 0.005)
    add("그 이득은 RNA·메틸화 층에서 남", "순위 MNAR 30%에서 RNA, 메틸화 차이 < 0 이고 단백질 |차이| ≤ 0.005",
        lambda c: dm.loc[c, "rna"] < 0 and dm.loc[c, "methyl"] < 0 and abs(dm.loc[c, "protein"]) <= 0.005)
    order = sorted([k for k in ns.columns if k.startswith("n")], key=lambda k: int(k[1:])) + ["full"]
    add("학습 환자가 늘수록 블록 오차 감소", "n100 → … → 전체에서 단조 감소",
        lambda c: bool((np.diff(ns.loc[c, order].dropna().values) < 0).all()))
    _, amp = X.table_biology()
    pr = X._seedmean(amp, ["cohort"], "pathway_r").pivot(index="cohort", columns="method", values="pathway_r")
    sr = X._seedmean(amp, ["cohort"], "pathway_sd_ratio").pivot(index="cohort", columns="method", values="pathway_sd_ratio")
    add("잔차가 경로 점수 진폭을 회복", "경로 SD 비율: 잔차 포함 > 잔차 없음", lambda c: sr.loc[c, F] > sr.loc[c, N])
    add("경로 순서 보존은 MIMIR가 MOCHI(잔차 포함)보다 높음", "경로 Spearman 상관: MIMIR > 최종 모형",
        lambda c: pr.loc[c, "MIMIR"] > pr.loc[c, F])

    def stage(c):
        p = X.root(c) / f"final_down_{c}" / "downstream_auc.tsv"
        d = pd.read_csv(p, sep="\t")
        d = d[(d.task == "Stage") & (d.imputed == "rna")]
        if d.empty:
            return None
        o = d[d.method == "oracle"].iloc[0]
        if o.ci_lo <= 0.5:          # 측정 자료로도 0.5 와 구분되지 않는 과제
            return None
        r, m = d[d.method == "Ridge-2to1"].iloc[0], d[d.method == "MIMIR"].iloc[0]
        f_ = d[d.method.str.startswith(F + "-s")]
        pts = [r.auc, m.auc, f_.auc.mean()]
        lo, hi = max(r.ci_lo, m.ci_lo, f_.ci_lo.mean()), min(r.ci_hi, m.ci_hi, f_.ci_hi.mean())
        return all(lo <= v <= hi for v in pts) and all(o.ci_lo <= v <= o.ci_hi for v in pts)
    add("병기 분류(보간 RNA): 세 보간기가 서로와 오라클의 구간 안", "AUROC가 서로의 95% 부트스트랩 구간과 오라클 구간 안. "
        "오라클 구간 하한 ≤ 0.5 이거나 과제가 없으면 판단 불가", stage)

    def surv(c):
        d = pd.read_csv(X.root(c) / f"final_surv_{c}" / "survival.tsv", sep="\t")
        d = d[d.eval_set == "heldout"]
        obs = d[(d.missing == "complete") & (d.method == "observed")].iloc[0]
        if obs.n_events < 20:
            return None
        x = d[d.missing == "missing-rna"]
        vals = [x[x.method == "Ridge-2to1"].c_index.iloc[0], x[x.method == "MIMIR"].c_index.iloc[0],
                x[x.method.str.startswith(F + "-s")].c_index.mean()]
        return all(abs(v - obs.c_index) <= 0.04 for v in vals)
    add("생존(보간 RNA): 교차 오믹스 보간기가 완전 관측의 0.04 안", "Ridge 2→1, MIMIR, 최종 모형의 C-index가 모두 완전 관측 ± 0.04. "
        "보류 환자 사건 < 20 이면 판단 불가", surv)
    return pd.DataFrame(rows), g, cell


def main():
    b, ctl, cr, w = X.load_bench(), X.load_ctl(), X.load_ladder(), X.load_wcorr()
    ns = {}
    for c in COHS:
        d = pd.read_csv(X.root(c) / f"final_nsweep_{c}" / "eval_summary.tsv", sep="\t")
        ns[c] = d[(d.mechanism == "block") & (d.modality == d.missing)].groupby("method").z_rmse.mean()
    ns = pd.DataFrame(ns).T
    V, g, cell = verdicts(b, ctl, cr, ns, w)
    L = []
    P = L.append
    head = sh("git", "rev-parse", "--short", "HEAD")
    branch = sh("git", "rev-parse", "--abbrev-ref", "HEAD")
    timing = pd.read_csv(X.EXT / "logs" / "timing.tsv", sep="\t", header=None, names=["step", "cohorts", "seeds", "sec", "status"])
    timing = timing[timing.step != "step"]
    timing["sec"] = pd.to_numeric(timing.sec, errors="coerce")
    off = sorted(set(b[b.method == "OmicsNMF-official"].cohort), key=COHS.index)

    P("# MOCHI 추가 실험 보고서 (JBHI 확장)\n")
    P(f"작성 2026-12-21, 단계 G 반영 2026-12-27, 암종 짝 검정 추가 2026-12-28. 이 문서는 `paper/final_ext/build_report.py`가 결과 파일을 읽어 만든다. "
      "수치는 모두 이번에 실행해 나온 파일의 값이고, 절마다 출처 경로를 적었다. 해석은 8절에 따로 모았다.\n")
    P("벤치마크(블록, MCAR, 순위 MNAR, 검출 한계형)의 확률적 비교군(MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans) 값은 "
      "학습 시드 세 개의 평균이다 (`results/ext/seeds3/`, `scripts/merge_baseline_seeds.py`가 시드 0 결과에 단계 G의 "
      "시드 1, 2를 합쳐 만든다). MOCHI 계열과 시드가 없는 방법의 값은 12월 21일 판과 같다. OmicsNMF·OmiTrans는 저자 기본 "
      "설정이다. 생물학 보존과 임상 과제의 MIMIR는 한 번 실행한 값이다. 단계 G의 나머지 결과(시드별 변동, 검출 한계형의 "
      "다른 정의, 격자 탐색, LGG 등급 과제)는 `EXT_REPORT_ADD.md`에 있고 1절 끝에 요약했다.\n")

    # ---- 1. 요약
    P("## 1. 요약\n")
    d_fm, d_nm, d_fr = g[F] - g["MIMIR"], g[N] - g["MIMIR"], g[F] - g["Ridge-2to1"]
    main = [m for m in cell.columns]

    def nb(mech, r, ms):
        return int(cell.loc[(mech, r)].idxmin(axis=1).isin(ms).sum())
    n = len(COHS)
    P(f"- 새 다섯 암종(LGG, BLCA, HNSC, STAD, THCA)을 기존과 같은 절차와 하이퍼파라미터로 돌렸다. 재조정은 하지 않았다.")
    P(f"- 블록 결측: 여덟 암종 중 {int(V.iloc[0][[U[c] for c in COHS]].eq(OK).sum())}개에서 Ridge가 최저다. "
      f"최종 모형은 Ridge 2→1보다 {d_fr.min():.3f}–{d_fr.max():.3f} 높고, MIMIR 대비 {s3(d_fm.min())} ~ {s3(d_fm.max())}이다 "
      f"(잔차 없는 모형은 {s3(d_nm.min())} ~ {s3(d_nm.max())}).")
    P(f"- 칸 결측 MCAR: 30%와 50%에서 최종 모형이 모든 비교군보다 낮은 암종이 {int(V.iloc[3][[U[c] for c in COHS]].eq(OK).sum())}개다. "
      f"70%와 90%는 softImpute-concat이 최저다 ({int(V.iloc[4][[U[c] for c in COHS]].eq(OK).sum())}개 암종).")
    P(f"- 칸 결측 순위 MNAR: 최종 모형이 최저인 암종 수는 30/50/70/90%에서 "
      f"{nb('mnar', 0.3, [F])}/{nb('mnar', 0.5, [F])}/{nb('mnar', 0.7, [F])}/{nb('mnar', 0.9, [F])}이다.")
    P(f"- 검출 한계형 MNAR(새 기전): 최종 모형이 최저인 암종 수는 10/30/50/70/90%에서 "
      + "/".join(str(nb("lod", r, [F])) for r in (0.1, 0.3, 0.5, 0.7, 0.9))
      + ", Ridge(1→1 또는 2→1)가 최저인 암종 수는 "
      + "/".join(str(nb("lod", r, ["Ridge-1to1", "Ridge-2to1"])) for r in (0.1, 0.3, 0.5, 0.7, 0.9)) + "이다.")
    wt = w[(w.method == F) & (w.split == "test")].groupby("cohort").wcorr.mean()
    wr = w[(w.method == F) & (w.split == "train")].groupby("cohort").wcorr.mean()
    P(f"- 계수 예측 상관(최종 모형, 암종 평균): 검사 분할 {wt.min():.2f}–{wt.max():.2f}, 학습 분할 {wr.min():.2f}–{wr.max():.2f}.")
    P(f"- OmicsNMF·OmiTrans(저자 코드, 기본 설정)는 {', '.join(U[c] for c in off)}에서 돌렸다 (BRCA는 기존 결과). "
      "검출 한계형 30/50/70%에서 OmicsNMF가 최저인 암종 수는 "
      + "/".join(str(nb("lod", r, ["OmicsNMF-official"])) for r in (0.3, 0.5, 0.7)) + "이다.")
    P("")

    # 단계 G 요약 (수치는 stage_g_data.py, 표는 EXT_REPORT_ADD.md)
    import stage_g_data as G
    _, gps, gs = G.load()
    shf = G.seed_shift(gps).set_index("Method")
    mn3 = [G.nbest(gs, "mnar", r, [F]) for r in (0.3, 0.5, 0.7, 0.9)]
    mc3 = [int(G.best(gs, "mcar", r).isin([F, N]).sum()) for r in (0.3, 0.5)]
    alt0 = max(G.nbest(gs, m, r, [F]) for m in G.LODS for r in (0.3, 0.5, 0.7))
    rt = [G.nbest(gs, "lod", r, G.RIDGE, G.MAIN_TUNED) for r in (0.3, 0.5, 0.7)]

    def m8(mech, rate, m):
        return G.pivot(gs, mech, rate)[m].mean()
    gr = G.load_grade()
    gr = gr[gr.imputed == "rna"].groupby("base").auc.mean()
    pr = G.paired_raw(gs, [F]).set_index(["mechanism", "rate"])
    sig = pr[pr.p_t_holm < 0.05]
    blk = pr.loc[("block", 1.0)]
    P(f"- 암종을 짝으로 한 검정(MOCHI − MIMIR, n = 8, 12월 28일 추가, 5.12절): 16개 조건 중 짝 t 검정이 Holm 보정 뒤에도 "
      f"유의한 조건은 {len(sig)}개이고, 그중 MOCHI가 낮은 조건이 {int((sig['diff'] < 0).sum())}개, 높은 조건이 "
      f"{int((sig['diff'] > 0).sum())}개다. 블록은 MOCHI가 {blk['diff']:.3f} 높고 p = {blk.p_t:.3f}(보정 전), "
      f"{blk.p_t_holm:.3f}(보정 후)이다.")
    P("\n단계 G (12월 22일 실행, 표는 `EXT_REPORT_ADD.md`):\n")
    P(f"- 비교군의 시드 변동: 세 시드 평균과 시드 0 단일 값의 차이는 최대 {shf['Max |shift|'].max():.3f} (OmicsNMF), MIMIR는 최대 "
      f"{shf.loc['MIMIR', 'Max |shift|']:.3f}이다. 시드 SD의 중앙값은 방법별로 {shf['Median seed SD'].min():.3f}–{shf['Median seed SD'].max():.3f}이다.")
    P(f"- 검출 한계형의 다른 정의 세 가지(층 전체 기준값, 학습 분할 기준값, 확률적 경계): 네 정의 모두 30–70%에서 최종 모형이 "
      + ("최저인 암종은 없다." if alt0 == 0 else f"최저인 암종은 많아야 {alt0}개다."))
    P(f"- OmicsNMF·OmiTrans 격자 탐색: 탐색 후 OmicsNMF의 여덟 암종 평균 z-RMSE는 블록 {m8('block', 1.0, 'OmicsNMF-official'):.3f} → "
      f"{m8('block', 1.0, 'OmicsNMF-tuned'):.3f}, 검출 한계 30% {m8('lod', 0.3, 'OmicsNMF-official'):.3f} → "
      f"{m8('lod', 0.3, 'OmicsNMF-tuned'):.3f}이다. 탐색 후 값을 쓰면 검출 한계 30/50/70%에서 Ridge가 최저인 암종 수는 "
      f"{'/'.join(map(str, rt))}이다.")
    P(f"- LGG 등급 과제(G3 대 G2, 보간 RNA AUROC): 오라클 {gr['oracle']:.3f}, Ridge 2→1 {gr['Ridge-2to1']:.3f}, MIMIR {gr['MIMIR']:.3f}, "
      f"최종 모형 {gr[F]:.3f}.\n")

    # ---- 2. 실행
    P("## 2. 실행 환경과 명령\n")
    P(f"- 브랜치 `{branch}`, 기준 커밋 `{head}`. 이 보고서는 그 커밋 위의 작업 트리에서 만들었다. 푸시하지 않았다.")
    P("- GPU: 1번(RTX A6000)만 사용. 0번은 다른 사용자의 작업이 쓰고 있었다.")
    P("- 단계 C, E는 tmux(`mochi_ext`, `mochi_e`)에서 돌렸다. 단계 D의 평가(약 9분)는 tmux가 아니라 세션 백그라운드로 돌렸다.")
    P("- 로그: `results/ext/logs/` (단계별 소요 시간은 `timing.tsv`).\n")
    P("```bash")
    P("# 단계 C: 새 다섯 암종 전체 실험 (MIMIR, 사다리 c0–c2, c3, 7-arm, 환자 수 곡선, 평가 7종)")
    P("bash scripts/run_ext.sh")
    P("python scripts/check_mimir_split_ext.py                     # MIMIR 분할 누수 확인")
    P("# 단계 D: 검출 한계형 MNAR 평가 (재학습 없음)")
    P('R=results/ext     LOD_OUT=results/ext COHORTS="lgg blca hnsc stad thca" GPU=1 bash scripts/eval_final.sh lod')
    P('R=results/current LOD_OUT=results/ext COHORTS="brca luad kirc"          GPU=1 bash scripts/eval_final.sh lod')
    P("# 단계 E: 계수 상관, OmicsNMF·OmiTrans (tmux)")
    P("tmux new -s mochi_e 'GPU=1 bash scripts/run_stage_e.sh'")
    P("# 단계 G: 비교군 시드 1·2, 검출 한계형의 다른 정의, 격자 탐색, LGG 등급 (tmux)")
    P("tmux new -s mochi_g 'GPU=1 bash scripts/run_stage_g.sh grade seeds lodvar'; GPU=1 TH=4 bash scripts/run_stage_g.sh grid tuned")
    P("python scripts/merge_baseline_seeds.py                      # 비교군 세 시드 요약 → results/ext/seeds3, _all3")
    P("# 단계 F: 표, 그림, 원고 틀, 이 보고서")
    P('MOCHI_TABLES_COHS="brca luad kirc lgg blca hnsc stad thca" MOCHI_TABLES_RES=results/ext/_all3 MOCHI_TABLES_BASELINE_SEEDS=3 \\')
    P("  MOCHI_TABLES_OUT=paper/final_ext/all8 python paper/final/make_tables.py")
    P("python paper/final_ext/build_tables_ext.py && python paper/final_ext/ext_figs.py")
    P("python paper/final_ext/build_frame_docx.py && python paper/final_ext/build_report.py")
    P("```\n")
    tt = timing.groupby("step", sort=False).agg(암종수=("cohorts", "count"), 합계_초=("sec", "sum"),
                                                 실패=("status", lambda s: int((s != "ok").sum()))).reset_index()
    tt["합계_초"] = tt["합계_초"].astype(int)
    P("단계별 소요 시간 (`results/ext/logs/timing.tsv`, 행 수는 기록된 실행 단위 수):\n")
    P(to_md(tt.rename(columns={"step": "단계", "암종수": "기록 행 수", "합계_초": "합계(초)", "실패": "실패 수"})))

    # ---- 3. 데이터
    P("## 3. 데이터\n")
    P("출처: `processed_data/gate_<암종>/feature_summary.tsv`, `sample_split.tsv`. 분할 70/15/15, 특징 선택은 학습 분할만 사용.\n")
    P(to_md(X.table_cohorts()))
    P("암종 선정 근거는 `results/ext/cohort_survey/`에 있다. LGG에는 병기 변수가 없어 병기 과제가 없다.\n")

    # ---- 4. 판정
    P("## 4. 기존 결론의 유지 여부 (암종별)\n")
    P("BRCA, LUAD, KIRC는 기존 결과(`results/current`)이고 나머지 다섯이 새 암종이다. "
      "판정은 아래 기준을 기계적으로 적용한 것이며, 기준은 이번 보고를 위해 정한 것이다(원 논문에 수치 기준이 없던 항목).\n")
    P(to_md(V))
    cnt = V[[U[c] for c in X.NEW]].apply(lambda r: f"{(r == OK).sum()} / {(r == NO).sum()} / {(r == NA).sum()}", axis=1)
    P("새 다섯 암종에서의 집계 (유지 / 유지 안 됨 / 판단 불가):\n")
    P(to_md(pd.DataFrame({"기존 결론": V["기존 결론"], "새 다섯 암종": cnt})))

    # ---- 5. 표별 수치
    P("## 5. 표별 핵심 수치와 출처\n")
    P("### 5.1 블록 결측 (층 평균 z-RMSE)\n")
    P("출처: `results/{current,ext}/final_bench_<암종>/eval_summary.tsv`, `final_c3_<암종>/`, "
      "`results/ext/final_official_<암종>/`. 원고 틀 Table II, xlsx `T1_block_zRMSE`, `E5_official_block`.\n")
    rows = ["Ridge-1to1", "Ridge-2to1", "OmicsNMF-official", "OmiTrans-official", "MIMIR", N, F]
    t = g[[m for m in rows if m in g]].T
    t.index = [X.LABEL.get(m, m) for m in t.index]
    t.loc["MOCHI − MIMIR"] = (g[F] - g["MIMIR"]).map(s3)
    t.loc["MOCHI − Ridge 2→1"] = (g[F] - g["Ridge-2to1"]).map(s3)
    t.loc["MOCHI − MOCHI w/o residual"] = (g[F] - g[N]).map(s3)
    t.index.name = "방법"
    P(to_md(wide(t)))

    P("### 5.2 칸 결측 30% (층 평균 z-RMSE)\n")
    P("출처: 5.1과 같은 파일, 검출 한계형은 `results/ext/final_lod_<암종>/`. 원고 틀 Table III, xlsx `T2_cell30_zRMSE`, `E2_LOD_by_layer`.\n")
    for mech, nm in (("mcar", "MCAR"), ("mnar", "순위 MNAR"), ("lod", "검출 한계형 MNAR")):
        p = cell.loc[(mech, 0.3)]
        rows = ["mean", "softImpute-concat", "Ridge-2to1", "OmicsNMF-official", "MIMIR", N, F]
        t = p[[m for m in rows if m in p]].T
        t.index = [X.LABEL.get(m, m) for m in t.index]
        t.loc["최저 방법"] = p.idxmin(axis=1).map(lambda m: X.LABEL.get(m, m))
        t.loc["MOCHI − MIMIR"] = (p[F] - p["MIMIR"]).map(s3)
        t.index.name = nm
        P(to_md(wide(t)))

    P("### 5.3 결측률별 최저 방법 (여덟 암종 중 암종 수)\n")
    P("출처: 5.2와 같음. xlsx `T3_cell_rate_curve`, `E1_LOD_rate_curve`. 원고 틀 Fig. 3, Fig. 4.\n")
    rr = []
    for mech, nm in (("mcar", "MCAR"), ("mnar", "순위 MNAR"), ("lod", "검출 한계형")):
        for r in (0.1, 0.3, 0.5, 0.7, 0.9):
            p = cell.loc[(mech, r)]
            vc = p.idxmin(axis=1).map(lambda m: X.LABEL.get(m, m)).value_counts()
            rr.append({"기전": nm, "결측률": f"{int(r * 100)}%", "최저 방법 (암종 수)": ", ".join(f"{k} {v}" for k, v in vc.items()),
                       "MOCHI − MIMIR": f"{s3((p[F] - p['MIMIR']).min())} ~ {s3((p[F] - p['MIMIR']).max())}",
                       "MOCHI < MIMIR": f"{int((p[F] < p['MIMIR']).sum())}/{n}",
                       "MOCHI − w/o residual": f"{s3((p[F] - p[N]).min())} ~ {s3((p[F] - p[N]).max())}",
                       "MOCHI − Ridge 2→1": f"{s3((p[F] - p['Ridge-2to1']).min())} ~ {s3((p[F] - p['Ridge-2to1']).max())}"})
    P(to_md(pd.DataFrame(rr)))
    P("검출 한계형 규칙: 특징마다 검사 분할의 관측값 중 낮은 쪽 q 비율을 전부 가린다(`missingness.lod_mask`). "
      "규칙이 결정적이어서 마스크는 하나이고, 표의 평균은 학습 시드 3개의 평균이다. 원래 빈 칸은 분위수 계산과 지표에서 뺐다.\n")

    P("### 5.4 칸 경로 사다리 (MCAR, 층 평균, 시드 짝 비교)\n")
    P("출처: `results/{current,ext}/lr_stage5c/cell_rate.tsv`. 원고 틀 Table IV, xlsx `T6_cell_ladder`.\n")
    wl = cr.pivot_table(index=["cohort", "seed", "rate"], columns="stage", values="cell_avg")
    a1, a2 = wl.c1 - wl.c0, wl.c2 - wl.c1
    hi = a1.index.get_level_values("rate") >= 0.3
    P(f"- c1 < c0 (칸 경로 주의): {int((a1 < 0).sum())} / {len(a1)} 짝, 결측률 30% 이상에서는 {int((a1[hi] < 0).sum())} / {int(hi.sum())}.")
    P(f"- c2 < c1 (내용 토큰): {int((a2 < 0).sum())} / {len(a2)} 짝.\n")
    t = pd.DataFrame({"c1 − c0 (평균)": a1.groupby("cohort").mean(), "c1 < c0 짝 수": (a1 < 0).groupby("cohort").sum().astype(str) + "/15",
                      "c2 − c1 (평균)": a2.groupby("cohort").mean(), "c2 < c1 짝 수": (a2 < 0).groupby("cohort").sum().astype(str) + "/15"}).T
    t.index.name = "항목"
    P(to_md(wide(t, 4)))

    P("### 5.5 NMF 채널 7-arm 제거실험\n")
    P("출처: `results/{current,ext}/final_ctl_<암종>/eval_summary.tsv`, 검출 한계형은 `results/ext/final_ctl_lod_<암종>/`. "
      "원고 틀 Table V, xlsx `T7_*`, `E3_ablation_3mech`.\n")
    c7 = ctl[ctl.method.isin(X.ARMS)]
    blk = c7[(c7.mechanism == "block") & (c7.modality == c7.missing)].groupby(["cohort", "method"]).z_rmse.mean().unstack()
    t = pd.DataFrame({"블록: arm 최대 − 최소": blk.max(1) - blk.min(1)})
    for mech, nm in (("mcar", "MCAR 30%"), ("mnar", "순위 MNAR 30%"), ("lod", "검출 한계형 30%")):
        x = c7[(c7.mechanism == mech) & np.isclose(c7.rate, 0.3)].groupby(["cohort", "modality", "method"]).z_rmse.mean().unstack()
        dd = (x.resid - x.ctl_base).unstack()
        for m in ("avg", "protein", "rna", "methyl"):
            t[f"{nm} resid − ctl_base ({X.MOD_LABEL[m]})"] = dd[m].map(s3)
    t = t.T
    t.index.name = "항목"
    P(to_md(wide(t)))
    P("검증 분할에서의 잔차 확인(MCAR/순위 MNAR)은 xlsx `T14_val_residual`에 있다 (`final_val_<암종>/`).\n")

    P("### 5.6 계수 예측 상관 (대상 층을 뺀 상태, 성분 20개 평균)\n")
    P("출처: `results/ext/final_wcorr/<암종>.tsv` (`eval_wcorr.py`). 원고 틀 Table VI, xlsx `E4_wcorr_summary`, `E4b_wcorr_by_seed`.\n")
    t = w.groupby(["method", "split", "cohort"]).wcorr.mean().unstack()
    t.index = [f"{X.LABEL.get(m, m)}, {'검사' if s == 'test' else '학습'} 분할" for m, s in t.index]
    t.index.name = "모형, 분할 (세 층·시드 평균)"
    P(to_md(wide(t)))
    lay = w[w.split == "test"].groupby(["method", "modality"]).wcorr.mean().unstack()[X.MODS]
    lay.index = [X.LABEL.get(m, m) for m in lay.index]
    lay.columns = [X.MOD_LABEL[m] for m in lay.columns]
    lay.index.name = "검사 분할, 여덟 암종 평균"
    P(to_md(lay.round(3).reset_index()))
    P("SAC 원고의 0.74–0.83은 학습 배치(층 탈락과 칸 가림이 적용된 상태)에서 잰 값이어서 위 학습 분할 값과 조건이 다르다. "
      "그 값은 이번에 다시 계산하지 않았다.\n")

    P("### 5.7 OmicsNMF, OmiTrans (저자 코드, 기본 설정)\n")
    P("출처: 학습 `results/ext/official/<암종>/` (`train_official.py`), 평가 `results/ext/final_official_<암종>/`, "
      "`final_official_lod_<암종>/`. BRCA는 `results/current/final_bench_brca/`. xlsx `E5_official_block`, `E6_official_cell30`.\n")
    P(to_md(X.supp_official(b)))
    to = timing[(timing.step == "train_official") & (timing.status == "ok")]
    if len(to):
        P("학습 소요 시간(두 방법 합계, 초): " + ", ".join(f"{U.get(r.cohorts, r.cohorts)} {int(r.sec)}" for r in to.itertuples()) + ".\n")

    P("### 5.8 학습 환자 수 곡선 (블록, 블록 경로 모형)\n")
    P("출처: `results/{current,ext}/final_nsweep_<암종>/eval_summary.tsv`. 원고 틀 Fig. 5, xlsx `T9_nsweep`.\n")
    order = sorted([k for k in ns.columns if k.startswith("n")], key=lambda k: int(k[1:])) + ["full"]
    t = ns[order].T
    t.index.name = "학습 환자 수"
    P(to_md(wide(t)))

    P("### 5.9 생물학 보존 (보간 RNA)\n")
    P("출처: `results/{current,ext}/final_amp_<암종>/amplitude.tsv`, `final_bio_<암종>/`. 원고 틀 Table VII, xlsx `T10`, `T11`.\n")
    _, amp = X.table_biology()
    for col, nm in (("pathway_r", "경로 점수 Spearman 상관"), ("pathway_sd_ratio", "경로 점수 SD 비율")):
        t = X._seedmean(amp, ["cohort"], col).pivot(index="method", columns="cohort", values=col)
        t = t.loc[[m for m in ["Ridge-2to1", "MIMIR", N, F] if m in t.index]]
        t.index = [X.LABEL.get(m, m) for m in t.index]
        t.index.name = nm
        P(to_md(wide(t)))

    P("### 5.10 임상 과제 (보간 RNA)\n")
    P("출처: `results/{current,ext}/final_down_<암종>/downstream_auc.tsv`, `final_surv_<암종>/survival.tsv` (보류 환자 = 검증 + 검사). "
      "원고 틀 Table VIII, xlsx `T12`, `T13`.\n")
    P(to_md(X.table_clinical()))

    P("### 5.11 MIMIR 분할 누수 확인 (새 암종)\n")
    P("출처: `results/ext/mimir_fixed/leak_check.tsv` (`scripts/check_mimir_split_ext.py`).\n")
    P(to_md(pd.read_csv(X.EXT / "mimir_fixed" / "leak_check.tsv", sep="\t")))

    P("### 5.12 암종을 짝으로 한 검정 (MOCHI 대 MIMIR)\n")
    P("출처: 5.1–5.3과 같은 결과 파일, 계산은 `stage_g_data.paired_raw`. xlsx `G5_paired_MOCHI_vs_MIMIR`. "
      "12월 28일에 추가했고 새로 돌린 실험은 없다.\n")
    P("단위는 암종(n = 8)이다. 조건(기전 × 결측률)마다 암종별 층 평균 z-RMSE(세 시드 평균)를 짝지어 모형 − MIMIR의 차이를 0과 "
      "비교했다. 음수면 모형이 낮다. 구간은 t 분포(자유도 7) 95% 구간, 검정은 양측 짝 t 검정과 정확 Wilcoxon 부호순위 검정이다. "
      "Holm 보정은 모형별로 16개 조건에 대해 했다. 암종이 8개면 Wilcoxon의 양측 p는 0.008(= 2/256)보다 작아질 수 없고, "
      "그래서 Holm 보정 뒤에는 0.125 아래로 내려가지 않는다.\n")
    P(to_md(G.paired_table(gs)))
    P("")

    # ---- 6. 대조
    P("## 6. 기존 표와의 대조\n")
    P("`paper/final/MOCHI_results_tables.xlsx`(세 암종, 비교군은 시드 0 단일 실행)의 각 시트 행이 "
      "`paper/final_ext/MOCHI_results_tables_ext.xlsx`의 같은 시트에 글자 그대로 있는지 센 결과다 "
      "(`paper/final_ext/check_old_tables.tsv`). 새 엑셀은 확률적 비교군이 세 시드 평균이라 벤치마크 시트(T1–T5)에서 그 값이 든 "
      "행이 달라진다. 넷째 열은 그 네 방법의 값을 지우고 다시 센 것으로, 0이면 나머지 값이 모두 그대로라는 뜻이다.\n")
    P(to_md(pd.read_csv(HERE / "check_old_tables.tsv", sep="\t")))
    P("코드 수정 뒤의 회귀 확인: `eval_final_bench.py`에 기전 선택 인자를 넣은 뒤 LGG의 잔차 모형(시드 0)을 MCAR/순위 MNAR 30%로 "
      "다시 평가해 `results/ext/final_c3_lgg/eval_raw.tsv`와 비교했고, 48행의 z-RMSE 차이 최댓값은 0이었다.\n")

    # ---- 7. 실행 안 함
    P("## 7. 실행하지 않은 것과 이유\n")
    P("처음 보고서(12월 21일)에서 실행 안 함으로 적었다가 단계 G(12월 22일)에서 실행한 항목은 그렇게 표시했다. "
      "수치는 `EXT_REPORT_ADD.md`.\n")
    miss = [c for c in COHS if c not in off]
    P(f"- OmicsNMF·OmiTrans: " + ("여덟 암종 모두 실행함." if not miss else f"{', '.join(U[c] for c in miss)}는 실행 안 함(이 보고서 작성 시점에 미완료)."))
    P("- OmicsNMF·OmiTrans의 하이퍼파라미터 탐색: 단계 G에서 실행함(방법당 9점 격자, 검증 z-RMSE로 선택, 선택한 설정으로 시드 3개). "
      "본문 표(1–6절)의 값은 저자 기본 설정이고, 탐색 후 값은 `EXT_REPORT_ADD.md` 3절에 있다.")
    P("- OmicsNMF의 THCA 첫 실행은 실패했다(`results/ext/logs/train_official_thca.log`, timing.tsv에 FAIL로 남김). "
      "학습 환자 262명을 32명씩 나누면 마지막 배치가 6명이라 성분 10개짜리 배치 NMF가 만들어지지 않았다. "
      "`official_wrap.py`에서 성분 수보다 작은 자투리 배치를 건너뛰게 고친 뒤 다시 돌렸다. "
      "다른 일곱 암종은 자투리 배치가 모두 10명 이상이라 이 수정의 영향이 없다(재실행하지 않음).")
    P("- 비교군(MOCHI 외)의 학습 시드 3개: 단계 G에서 실행함(MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans의 시드 1, 2 추가). "
      "1–6절의 벤치마크 값에 세 시드 평균으로 반영했다. 생물학 보존, 임상 과제의 MIMIR는 시드 0 하나다.")
    P("- 검출 한계형의 마스크 시드 3개: 해당 없음. 규칙이 결정적이라 마스크가 하나다.")
    P("- 검출 한계형의 다른 정의(층 전체 분위수, 학습 분할 기준값, 확률적 경계): 단계 G에서 실행함. "
      "확률적 경계의 잡음 크기는 0.5 하나만 돌렸다.")
    P("- 검출 한계형의 검증 분할 평가: 실행 안 함. 설계안에 없었다.")
    P("- LGG 병기 과제: 실행 불가. Xena 임상 행렬에 병기 변수가 없다. 단계 G에서 조직학적 등급(G3 대 G2) 과제로 대신 평가했다.")
    P("- 생물학 보존, 하위과제, 생존 분석을 MIMIR 시드 1, 2로 반복하는 일: 실행 안 함. 단계 G의 추가 시드는 벤치마크만 평가했다.")
    P("- `paper/final/`(세 암종 문서와 엑셀)의 비교군 값을 세 시드 평균으로 바꾸는 일: 하지 않았다. 그 폴더는 시드 0 단일 실행 그대로다.")
    P("- 탐색 후 OmicsNMF가 MNAR 두 기전에서 기본 설정보다 나빠진 원인 확인: 실행 안 함.")
    P("- SAC 원고의 학습 배치 계수 상관(0.74–0.83) 재계산: 실행 안 함. 학습·검사 분할 값으로 대체했다.")
    P("- 원고 틀 Word 파일의 조판 확인(PDF 변환): 실행 안 함. 서버에 LibreOffice가 없다. python-docx로 문단, 표, 그림 수만 확인했다.")
    P("- `paper/final/`의 기존 그림 교체, 푸시: 하지 않았다.\n")

    # ---- 8. 해석
    P("## 8. 해석 (수치와 분리)\n")
    P("아래는 확인하지 않은 추정이다.\n")
    P("- 검출 한계형에서 30–70% 구간에 Ridge와 OmicsNMF가 앞서는 것은, 한 특징의 낮은 값이 예외 없이 가려지면 같은 층의 남은 값에 "
      "낮은 쪽 단서가 없어지고 다른 층에서 직접 예측하는 방법이 유리해지기 때문일 수 있다. 원인을 가르는 실험은 하지 않았다. OmicsNMF는 블록과 MCAR에서 가장 약한 축인데 이 기전에서만 앞서므로, 예측값이 전반적으로 낮게 치우쳐 낮은 값만 가려진 평가에서 유리했을 가능성도 있다. 예측 편향은 재 보지 않았다.")
    P("- 잔차가 블록에서 손해이고 MNAR 칸에서 이득인 것은, 잔차가 예측 계수로 만든 저랭크 성분을 더해 평균 쪽으로 줄어든 값을 "
      "되돌리기 때문으로 보인다. 경로 SD 비율이 올라가는 것과 방향이 같다.")
    P("- 검사 분할의 계수 상관이 학습 분할보다 뚜렷이 낮으므로, 계수 머리의 출력을 성분 수준 해석의 근거로 쓰려면 "
      "주장을 낮춰야 한다고 본다.")
    P("- 블록에서 LGG의 잔차 손해가 큰 것은 시드 하나의 영향일 수 있다(시드 SD가 가장 큼). 시드를 늘려 보지는 않았다.\n")

    # ---- 9. 산출물
    P("## 9. 산출물\n")
    P("- `paper/final_ext/MOCHI_JBHI_manuscript_ext_261228.docx`: `MOCHI_JBHI_manuscript_frame_261218.docx`와 같은 구성에 여덟 암종 결과와 "
      "단계 G 결과(비교군 세 시드 평균의 본문 표와 그림, IV-I절, Table VIII의 LGG 등급 행, 보충 표 S14–S17, 암종 짝 검정 문단과 보충 표 S18)를 채운 원고 틀. "
      "노란 표시는 저자 결정이 필요한 메모. 본문에 고정해 쓴 주장은 빌드할 때 결과 파일과 자동 대조한다. "
      "`MOCHI_JBHI_manuscript_ext_261227.docx`는 암종 짝 검정을 넣기 전 판, `MOCHI_JBHI_manuscript_ext_261221.docx`는 단계 G 반영 전 판이다.")
    P("- `paper/final_ext/MOCHI_results_tables_ext.xlsx`: 여덟 암종 통합 표 + 새 실험 시트 E1–E6 + 단계 G 시트 G1–G4, G_long, 암종 짝 검정 시트 G5. `tables_md/`에 같은 표의 md.")
    P("- `paper/final_ext/EXT_REPORT_ADD.md`: 단계 G 보고서. `stage_g_long.tsv`는 그 긴 표.")
    P("- `paper/final_ext/figures/`: fig2_block, fig3_cell_mcar_mnar, fig4_cell_detection_limit, fig5_nsweep, fig6_size_vs_error, figS_cell_ladder (PNG 600 dpi + PDF).")
    P("- `paper/final_ext/all8/`: `make_tables.py`를 여덟 암종으로 돌린 원본. `tables_md/new5_only/`: 새 다섯 암종만의 초기 표.")
    P("- 코드: `missingness.py`(lod_mask), `eval_final_bench.py`(--mechanisms), `eval_wcorr.py`, `scripts/eval_final.sh`(lod), "
      "`scripts/run_stage_e.sh`, `scripts/run_stage_g.sh`, `scripts/select_official_grid.py`, `scripts/merge_baseline_seeds.py`, `scripts/check_mimir_split_ext.py`, "
      "`paper/final/paper_figs.py`, `paper/final_ext/*.py`.\n")

    # ---- 10. 결정
    P("## 10. 결정이 필요한 사항\n")
    P(f"1. 주 모형. 12월 20일에 잔차 포함 모형으로 정했지만, 블록에서는 잔차 없는 쪽이 여덟 암종 모두에서 같거나 낮다 "
      f"(차이 {s3((g[F] - g[N]).min())} ~ {s3((g[F] - g[N]).max())}). 틀 문서(12월 18일)는 잔차 없는 모형을 주 모형으로 적고 있었다.")
    P("2. 검출 한계형 결과를 본문에 넣을 범위. 30–70%에서 MOCHI가 Ridge에 뒤진다.")
    P("3. 계수 예측 상관을 근거로 한 해석 가능성 주장의 수위.")
    P("4. 그림 폭. 여러 암종을 나란히 놓은 그림은 두 단 폭(7.16 in) 기준이다.")
    P("5. OmicsNMF·OmiTrans를 본문 표에 기본 설정으로 둘지 탐색 후 값으로 바꿀지. 지금은 기본 설정이 본문, 탐색 후 값이 "
      "민감도 분석이다. 탐색 후 값을 쓰면 검출 한계형 30–70%의 최저 방법이 OmicsNMF에서 Ridge로 바뀐다.")
    P("6. `paper/final/`의 세 암종 문서도 세 시드 평균으로 맞출지.")
    (HERE / "EXT_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("saved", HERE / "EXT_REPORT.md", len(L), "lines")


if __name__ == "__main__":
    main()
