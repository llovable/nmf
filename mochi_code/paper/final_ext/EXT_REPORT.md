# MOCHI 추가 실험 보고서 (JBHI 확장)

작성 2026-12-21, 단계 G 반영 2026-12-27, 암종 짝 검정 추가 2026-12-28. 이 문서는 `paper/final_ext/build_report.py`가 결과 파일을 읽어 만든다. 수치는 모두 이번에 실행해 나온 파일의 값이고, 절마다 출처 경로를 적었다. 해석은 8절에 따로 모았다.

벤치마크(블록, MCAR, 순위 MNAR, 검출 한계형)의 확률적 비교군(MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans) 값은 학습 시드 세 개의 평균이다 (`results/ext/seeds3/`, `scripts/merge_baseline_seeds.py`가 시드 0 결과에 단계 G의 시드 1, 2를 합쳐 만든다). MOCHI 계열과 시드가 없는 방법의 값은 12월 21일 판과 같다. OmicsNMF·OmiTrans는 저자 기본 설정이다. 생물학 보존과 임상 과제의 MIMIR는 한 번 실행한 값이다. 단계 G의 나머지 결과(시드별 변동, 검출 한계형의 다른 정의, 격자 탐색, LGG 등급 과제)는 `EXT_REPORT_ADD.md`에 있고 1절 끝에 요약했다.

## 1. 요약

- 새 다섯 암종(LGG, BLCA, HNSC, STAD, THCA)을 기존과 같은 절차와 하이퍼파라미터로 돌렸다. 재조정은 하지 않았다.
- 블록 결측: 여덟 암종 중 8개에서 Ridge가 최저다. 최종 모형은 Ridge 2→1보다 0.011–0.034 높고, MIMIR 대비 −0.001 ~ +0.029이다 (잔차 없는 모형은 −0.003 ~ +0.008).
- 칸 결측 MCAR: 30%와 50%에서 최종 모형이 모든 비교군보다 낮은 암종이 8개다. 70%와 90%는 softImpute-concat이 최저다 (8개 암종).
- 칸 결측 순위 MNAR: 최종 모형이 최저인 암종 수는 30/50/70/90%에서 8/7/7/8이다.
- 검출 한계형 MNAR(새 기전): 최종 모형이 최저인 암종 수는 10/30/50/70/90%에서 7/0/0/0/6, Ridge(1→1 또는 2→1)가 최저인 암종 수는 0/1/2/5/1이다.
- 계수 예측 상관(최종 모형, 암종 평균): 검사 분할 0.55–0.63, 학습 분할 0.66–0.85.
- OmicsNMF·OmiTrans(저자 코드, 기본 설정)는 BRCA, LUAD, KIRC, LGG, BLCA, HNSC, STAD, THCA에서 돌렸다 (BRCA는 기존 결과). 검출 한계형 30/50/70%에서 OmicsNMF가 최저인 암종 수는 7/6/3이다.

- 암종을 짝으로 한 검정(MOCHI − MIMIR, n = 8, 12월 28일 추가, 5.12절): 16개 조건 중 짝 t 검정이 Holm 보정 뒤에도 유의한 조건은 12개이고, 그중 MOCHI가 낮은 조건이 9개, 높은 조건이 3개다. 블록은 MOCHI가 0.009 높고 p = 0.020(보정 전), 0.079(보정 후)이다.

단계 G (12월 22일 실행, 표는 `EXT_REPORT_ADD.md`):

- 비교군의 시드 변동: 세 시드 평균과 시드 0 단일 값의 차이는 최대 0.068 (OmicsNMF), MIMIR는 최대 0.009이다. 시드 SD의 중앙값은 방법별로 0.002–0.008이다.
- 검출 한계형의 다른 정의 세 가지(층 전체 기준값, 학습 분할 기준값, 확률적 경계): 네 정의 모두 30–70%에서 최종 모형이 최저인 암종은 없다.
- OmicsNMF·OmiTrans 격자 탐색: 탐색 후 OmicsNMF의 여덟 암종 평균 z-RMSE는 블록 0.928 → 0.888, 검출 한계 30% 0.934 → 1.072이다. 탐색 후 값을 쓰면 검출 한계 30/50/70%에서 Ridge가 최저인 암종 수는 8/8/8이다.
- LGG 등급 과제(G3 대 G2, 보간 RNA AUROC): 오라클 0.745, Ridge 2→1 0.714, MIMIR 0.707, 최종 모형 0.719.

## 2. 실행 환경과 명령

- 브랜치 `ext/jbhi-cohorts`, 기준 커밋 `832f136`. 이 보고서는 그 커밋 위의 작업 트리에서 만들었다. 푸시하지 않았다.
- GPU: 1번(RTX A6000)만 사용. 0번은 다른 사용자의 작업이 쓰고 있었다.
- 단계 C, E는 tmux(`mochi_ext`, `mochi_e`)에서 돌렸다. 단계 D의 평가(약 9분)는 tmux가 아니라 세션 백그라운드로 돌렸다.
- 로그: `results/ext/logs/` (단계별 소요 시간은 `timing.tsv`).

```bash
# 단계 C: 새 다섯 암종 전체 실험 (MIMIR, 사다리 c0–c2, c3, 7-arm, 환자 수 곡선, 평가 7종)
bash scripts/run_ext.sh
python scripts/check_mimir_split_ext.py                     # MIMIR 분할 누수 확인
# 단계 D: 검출 한계형 MNAR 평가 (재학습 없음)
R=results/ext     LOD_OUT=results/ext COHORTS="lgg blca hnsc stad thca" GPU=1 bash scripts/eval_final.sh lod
R=results/current LOD_OUT=results/ext COHORTS="brca luad kirc"          GPU=1 bash scripts/eval_final.sh lod
# 단계 E: 계수 상관, OmicsNMF·OmiTrans (tmux)
tmux new -s mochi_e 'GPU=1 bash scripts/run_stage_e.sh'
# 단계 G: 비교군 시드 1·2, 검출 한계형의 다른 정의, 격자 탐색, LGG 등급 (tmux)
tmux new -s mochi_g 'GPU=1 bash scripts/run_stage_g.sh grade seeds lodvar'; GPU=1 TH=4 bash scripts/run_stage_g.sh grid tuned
python scripts/merge_baseline_seeds.py                      # 비교군 세 시드 요약 → results/ext/seeds3, _all3
# 단계 F: 표, 그림, 원고 틀, 이 보고서
MOCHI_TABLES_COHS="brca luad kirc lgg blca hnsc stad thca" MOCHI_TABLES_RES=results/ext/_all3 MOCHI_TABLES_BASELINE_SEEDS=3 \
  MOCHI_TABLES_OUT=paper/final_ext/all8 python paper/final/make_tables.py
python paper/final_ext/build_tables_ext.py && python paper/final_ext/ext_figs.py
python paper/final_ext/build_frame_docx.py && python paper/final_ext/build_report.py
```

단계별 소요 시간 (`results/ext/logs/timing.tsv`, 행 수는 기록된 실행 단위 수):

| 단계 | 기록 행 수 | 합계(초) | 실패 수 |
|---|---|---|---|
| fetch_lgg | 1 | 135 | 0 |
| fetch_blca | 1 | 102 | 0 |
| fetch_hnsc | 1 | 116 | 0 |
| fetch_stad | 1 | 94 | 0 |
| fetch_thca | 1 | 119 | 0 |
| mimir | 1 | 51 | 0 |
| stage5c | 1 | 1787 | 0 |
| c3 | 1 | 450 | 0 |
| ablate | 1 | 2826 | 0 |
| nsweep | 1 | 1176 | 0 |
| eval_bench | 1 | 1683 | 0 |
| eval_c3 | 1 | 202 | 0 |
| eval_val | 1 | 231 | 0 |
| eval_ctl | 1 | 222 | 0 |
| eval_nsweep | 1 | 154 | 0 |
| eval_cell_rate | 1 | 14 | 0 |
| eval_clinical | 1 | 814 | 0 |
| eval_lod | 2 | 534 | 0 |
| eval_wcorr | 8 | 29 | 0 |
| eval_ctl_lod | 8 | 147 | 0 |
| train_official | 8 | 1388 | 1 |
| eval_official | 7 | 141 | 0 |
| eval_official_lod | 7 | 82 | 0 |
| eval_grade | 1 | 131 | 0 |
| seed_mimir | 16 | 352 | 0 |
| grid_onmf | 72 | 18228 | 0 |
| seed_official | 16 | 4478 | 0 |
| seed_eval | 16 | 749 | 0 |
| grid_ot | 72 | 4717 | 0 |
| tuned_select | 1 | 13 | 0 |
| tuned_eval | 24 | 830 | 0 |
| tuned_train | 16 | 2573 | 0 |
| eval_lodvar | 8 | 1908 | 0 |

## 3. 데이터

출처: `processed_data/gate_<암종>/feature_summary.tsv`, `sample_split.tsv`. 분할 70/15/15, 특징 선택은 학습 분할만 사용.

| Cohort | N total | N train | N validation | N test | RNA features | Protein features | Methylation features | Protein missing rate | Methylation missing rate |
|---|---|---|---|---|---|---|---|---|---|
| BRCA | 631 | 441 | 94 | 96 | 2000 | 487 | 5000 | 6.5% | 11.9% |
| LUAD | 319 | 223 | 47 | 49 | 2000 | 487 | 5000 | 6.6% | 9.6% |
| KIRC | 291 | 203 | 43 | 45 | 2000 | 487 | 5000 | 23.2% | 10.1% |
| LGG | 429 | 300 | 64 | 65 | 2000 | 487 | 5000 | 6.2% | 6.4% |
| BLCA | 338 | 236 | 50 | 52 | 2000 | 487 | 5000 | 6.2% | 10.6% |
| HNSC | 347 | 242 | 52 | 53 | 2000 | 487 | 5000 | 6.2% | 7.2% |
| STAD | 296 | 207 | 44 | 45 | 2000 | 487 | 5000 | 6.0% | 10.0% |
| THCA | 375 | 262 | 56 | 57 | 2000 | 487 | 5000 | 6.2% | 7.8% |

암종 선정 근거는 `results/ext/cohort_survey/`에 있다. LGG에는 병기 변수가 없어 병기 과제가 없다.

## 4. 기존 결론의 유지 여부 (암종별)

BRCA, LUAD, KIRC는 기존 결과(`results/current`)이고 나머지 다섯이 새 암종이다. 판정은 아래 기준을 기계적으로 적용한 것이며, 기준은 이번 보고를 위해 정한 것이다(원 논문에 수치 기준이 없던 항목).

| 기존 결론 | 판정 기준 | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|---|
| 블록: Ridge가 가장 정확 | 층 평균 z-RMSE 최저 방법이 Ridge 1→1 또는 2→1 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 블록: MOCHI(잔차 없음)와 MIMIR가 동률 | |차이| ≤ 0.010 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 블록: MOCHI(잔차 포함, 최종 모형)와 MIMIR가 동률 | |차이| ≤ 0.010 | 유지 | 유지 | 유지 안 됨 | 유지 안 됨 | 유지 | 유지 | 유지 | 유지 |
| MCAR 30%·50%: MOCHI가 모든 비교군보다 낮음 | 두 결측률 모두에서 최종 모형 < 비교군 최저 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| MCAR 70%·90%: softImpute-concat이 최저 | 두 결측률 모두에서 최저 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 순위 MNAR 10%: MIMIR가 최저 | 최저 방법이 MIMIR | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 순위 MNAR 30–90%: MOCHI(잔차 포함)가 최저 | 네 결측률 모두에서 최저 | 유지 | 유지 | 유지 | 유지 안 됨 | 유지 | 유지 | 유지 | 유지 |
| 칸 경로 주의(c1)가 평균 융합(c0)보다 낮음 (MCAR ≥30%) | 결측률 0.3–0.9 모두에서 시드 평균 c1 < c0 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 안 됨 | 유지 |
| 내용 토큰(c2)의 추가 이득은 일관되지 않음 | 결측률 다섯 개의 시드 평균 c2 − c1 부호가 섞여 있거나 |평균| < 0.003 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| NMF 채널은 블록 정확도에 중립 | 7-arm의 블록 평균 최대 − 최소 ≤ 0.010 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| NMF 잔차의 이득은 MNAR에만 있음 (검사 분할, 30%) | 순위 MNAR에서 resid − ctl_base < −0.005 이고 MCAR에서 |차이| ≤ 0.005 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 그 이득은 RNA·메틸화 층에서 남 | 순위 MNAR 30%에서 RNA, 메틸화 차이 < 0 이고 단백질 |차이| ≤ 0.005 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 학습 환자가 늘수록 블록 오차 감소 | n100 → … → 전체에서 단조 감소 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 잔차가 경로 점수 진폭을 회복 | 경로 SD 비율: 잔차 포함 > 잔차 없음 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 경로 순서 보존은 MIMIR가 MOCHI(잔차 포함)보다 높음 | 경로 Spearman 상관: MIMIR > 최종 모형 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 |
| 병기 분류(보간 RNA): 세 보간기가 서로와 오라클의 구간 안 | AUROC가 서로의 95% 부트스트랩 구간과 오라클 구간 안. 오라클 구간 하한 ≤ 0.5 이거나 과제가 없으면 판단 불가 | 유지 | 판단 불가 | 유지 | 판단 불가 | 유지 | 판단 불가 | 판단 불가 | 유지 |
| 생존(보간 RNA): 교차 오믹스 보간기가 완전 관측의 0.04 안 | Ridge 2→1, MIMIR, 최종 모형의 C-index가 모두 완전 관측 ± 0.04. 보류 환자 사건 < 20 이면 판단 불가 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 유지 | 판단 불가 |

새 다섯 암종에서의 집계 (유지 / 유지 안 됨 / 판단 불가):

| 기존 결론 | 새 다섯 암종 |
|---|---|
| 블록: Ridge가 가장 정확 | 5 / 0 / 0 |
| 블록: MOCHI(잔차 없음)와 MIMIR가 동률 | 5 / 0 / 0 |
| 블록: MOCHI(잔차 포함, 최종 모형)와 MIMIR가 동률 | 4 / 1 / 0 |
| MCAR 30%·50%: MOCHI가 모든 비교군보다 낮음 | 5 / 0 / 0 |
| MCAR 70%·90%: softImpute-concat이 최저 | 5 / 0 / 0 |
| 순위 MNAR 10%: MIMIR가 최저 | 5 / 0 / 0 |
| 순위 MNAR 30–90%: MOCHI(잔차 포함)가 최저 | 4 / 1 / 0 |
| 칸 경로 주의(c1)가 평균 융합(c0)보다 낮음 (MCAR ≥30%) | 4 / 1 / 0 |
| 내용 토큰(c2)의 추가 이득은 일관되지 않음 | 5 / 0 / 0 |
| NMF 채널은 블록 정확도에 중립 | 5 / 0 / 0 |
| NMF 잔차의 이득은 MNAR에만 있음 (검사 분할, 30%) | 5 / 0 / 0 |
| 그 이득은 RNA·메틸화 층에서 남 | 5 / 0 / 0 |
| 학습 환자가 늘수록 블록 오차 감소 | 5 / 0 / 0 |
| 잔차가 경로 점수 진폭을 회복 | 5 / 0 / 0 |
| 경로 순서 보존은 MIMIR가 MOCHI(잔차 포함)보다 높음 | 5 / 0 / 0 |
| 병기 분류(보간 RNA): 세 보간기가 서로와 오라클의 구간 안 | 2 / 0 / 3 |
| 생존(보간 RNA): 교차 오믹스 보간기가 완전 관측의 0.04 안 | 4 / 0 / 1 |

## 5. 표별 핵심 수치와 출처

### 5.1 블록 결측 (층 평균 z-RMSE)

출처: `results/{current,ext}/final_bench_<암종>/eval_summary.tsv`, `final_c3_<암종>/`, `results/ext/final_official_<암종>/`. 원고 틀 Table II, xlsx `T1_block_zRMSE`, `E5_official_block`.

| 방법 | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| Ridge 1→1 | 0.834 | 0.854 | 0.875 | 0.776 | 0.850 | 0.879 | 0.881 | 0.821 |
| Ridge 2→1 | 0.818 | 0.836 | 0.856 | 0.776 | 0.832 | 0.875 | 0.861 | 0.805 |
| OmicsNMF | 0.901 | 0.943 | 1.011 | 0.843 | 0.928 | 0.954 | 0.958 | 0.889 |
| OmiTrans | 0.871 | 0.894 | 0.914 | 0.815 | 0.892 | 0.917 | 0.914 | 0.862 |
| MIMIR | 0.832 | 0.848 | 0.867 | 0.781 | 0.846 | 0.888 | 0.871 | 0.816 |
| MOCHI w/o NMF residual | 0.836 | 0.844 | 0.868 | 0.785 | 0.849 | 0.887 | 0.876 | 0.823 |
| MOCHI | 0.837 | 0.846 | 0.878 | 0.810 | 0.854 | 0.897 | 0.876 | 0.824 |
| MOCHI − MIMIR | +0.005 | −0.001 | +0.011 | +0.029 | +0.008 | +0.009 | +0.005 | +0.008 |
| MOCHI − Ridge 2→1 | +0.019 | +0.011 | +0.022 | +0.034 | +0.022 | +0.022 | +0.015 | +0.019 |
| MOCHI − MOCHI w/o residual | +0.002 | +0.002 | +0.010 | +0.025 | +0.005 | +0.010 | +0.000 | +0.000 |

### 5.2 칸 결측 30% (층 평균 z-RMSE)

출처: 5.1과 같은 파일, 검출 한계형은 `results/ext/final_lod_<암종>/`. 원고 틀 Table III, xlsx `T2_cell30_zRMSE`, `E2_LOD_by_layer`.

| MCAR | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| Mean | 0.985 | 1.008 | 1.013 | 0.995 | 0.976 | 0.996 | 1.009 | 1.002 |
| softImpute-concat | 0.744 | 0.768 | 0.784 | 0.677 | 0.763 | 0.769 | 0.747 | 0.726 |
| Ridge 2→1 | 0.834 | 0.851 | 0.868 | 0.798 | 0.842 | 0.883 | 0.870 | 0.826 |
| OmicsNMF | 0.904 | 0.957 | 1.013 | 0.850 | 0.925 | 0.956 | 0.963 | 0.894 |
| MIMIR | 0.683 | 0.699 | 0.723 | 0.630 | 0.701 | 0.706 | 0.680 | 0.681 |
| MOCHI w/o NMF residual | 0.665 | 0.686 | 0.710 | 0.608 | 0.686 | 0.693 | 0.667 | 0.665 |
| MOCHI | 0.665 | 0.684 | 0.710 | 0.610 | 0.688 | 0.693 | 0.666 | 0.663 |
| 최저 방법 | MOCHI | MOCHI | MOCHI w/o NMF residual | MOCHI w/o NMF residual | MOCHI w/o NMF residual | MOCHI w/o NMF residual | MOCHI | MOCHI |
| MOCHI − MIMIR | −0.018 | −0.014 | −0.012 | −0.020 | −0.014 | −0.014 | −0.014 | −0.018 |

| 순위 MNAR | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| Mean | 0.915 | 0.944 | 0.922 | 0.940 | 0.898 | 0.937 | 0.928 | 0.923 |
| softImpute-concat | 0.729 | 0.749 | 0.763 | 0.660 | 0.754 | 0.753 | 0.728 | 0.738 |
| Ridge 2→1 | 0.780 | 0.791 | 0.788 | 0.747 | 0.784 | 0.822 | 0.792 | 0.766 |
| OmicsNMF | 0.790 | 0.778 | 0.848 | 0.767 | 0.807 | 0.806 | 0.798 | 0.792 |
| MIMIR | 0.686 | 0.696 | 0.710 | 0.648 | 0.694 | 0.709 | 0.673 | 0.679 |
| MOCHI w/o NMF residual | 0.685 | 0.700 | 0.715 | 0.644 | 0.699 | 0.710 | 0.677 | 0.684 |
| MOCHI | 0.674 | 0.688 | 0.707 | 0.637 | 0.689 | 0.697 | 0.664 | 0.672 |
| 최저 방법 | MOCHI | MOCHI | MOCHI | MOCHI | MOCHI | MOCHI | MOCHI | MOCHI |
| MOCHI − MIMIR | −0.012 | −0.009 | −0.003 | −0.011 | −0.006 | −0.011 | −0.009 | −0.007 |

| 검출 한계형 MNAR | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| Mean | 1.172 | 1.207 | 1.180 | 1.218 | 1.142 | 1.206 | 1.180 | 1.177 |
| softImpute-concat | 1.143 | 1.139 | 1.153 | 1.017 | 1.174 | 1.178 | 1.119 | 1.131 |
| Ridge 2→1 | 1.006 | 1.014 | 1.016 | 0.988 | 1.020 | 1.028 | 0.972 | 0.966 |
| OmicsNMF | 0.939 | 0.859 | 0.936 | 1.032 | 0.959 | 0.906 | 0.881 | 0.962 |
| MIMIR | 1.067 | 1.050 | 1.063 | 1.071 | 1.044 | 1.077 | 1.027 | 1.034 |
| MOCHI w/o NMF residual | 1.072 | 1.059 | 1.070 | 1.090 | 1.056 | 1.086 | 1.038 | 1.056 |
| MOCHI | 1.058 | 1.040 | 1.056 | 1.077 | 1.041 | 1.069 | 1.020 | 1.050 |
| 최저 방법 | OmicsNMF | OmicsNMF | OmicsNMF | Ridge 1→1 | OmicsNMF | OmicsNMF | OmicsNMF | OmicsNMF |
| MOCHI − MIMIR | −0.008 | −0.010 | −0.006 | +0.006 | −0.003 | −0.007 | −0.007 | +0.016 |

### 5.3 결측률별 최저 방법 (여덟 암종 중 암종 수)

출처: 5.2와 같음. xlsx `T3_cell_rate_curve`, `E1_LOD_rate_curve`. 원고 틀 Fig. 3, Fig. 4.

| 기전 | 결측률 | 최저 방법 (암종 수) | MOCHI − MIMIR | MOCHI < MIMIR | MOCHI − w/o residual | MOCHI − Ridge 2→1 |
|---|---|---|---|---|---|---|
| MCAR | 10% | MOCHI 4, MIMIR 3, MOCHI w/o NMF residual 1 | −0.005 ~ +0.003 | 5/8 | −0.004 ~ +0.001 | −0.216 ~ −0.150 |
| MCAR | 30% | MOCHI w/o NMF residual 4, MOCHI 4 | −0.020 ~ −0.012 | 8/8 | −0.002 ~ +0.001 | −0.205 ~ −0.155 |
| MCAR | 50% | MOCHI w/o NMF residual 4, MOCHI 4 | −0.029 ~ −0.019 | 8/8 | −0.002 ~ +0.004 | −0.174 ~ −0.132 |
| MCAR | 70% | softImpute-concat 8 | −0.027 ~ −0.015 | 8/8 | −0.002 ~ +0.007 | −0.117 ~ −0.087 |
| MCAR | 90% | softImpute-concat 8 | −0.014 ~ −0.004 | 8/8 | −0.003 ~ +0.007 | −0.042 ~ −0.029 |
| 순위 MNAR | 10% | MIMIR 8 | +0.004 ~ +0.013 | 0/8 | −0.002 ~ +0.003 | −0.175 ~ −0.113 |
| 순위 MNAR | 30% | MOCHI 8 | −0.012 ~ −0.003 | 8/8 | −0.013 ~ −0.007 | −0.127 ~ −0.081 |
| 순위 MNAR | 50% | MOCHI 7, softImpute-concat 1 | −0.015 ~ −0.006 | 8/8 | −0.020 ~ −0.011 | −0.063 ~ −0.037 |
| 순위 MNAR | 70% | MOCHI 7, Ridge 2→1 1 | −0.011 ~ −0.002 | 8/8 | −0.018 ~ −0.012 | −0.026 ~ +0.001 |
| 순위 MNAR | 90% | MOCHI 8 | −0.014 ~ −0.005 | 8/8 | −0.012 ~ −0.004 | −0.036 ~ −0.019 |
| 검출 한계형 | 10% | MOCHI 7, softImpute-concat 1 | −0.041 ~ −0.024 | 8/8 | −0.019 ~ −0.004 | −0.196 ~ −0.120 |
| 검출 한계형 | 30% | OmicsNMF 7, Ridge 1→1 1 | −0.010 ~ +0.016 | 6/8 | −0.019 ~ −0.006 | +0.021 ~ +0.088 |
| 검출 한계형 | 50% | OmicsNMF 6, Ridge 2→1 2 | +0.006 ~ +0.031 | 0/8 | −0.018 ~ −0.004 | +0.075 ~ +0.138 |
| 검출 한계형 | 70% | Ridge 2→1 4, OmicsNMF 3, Ridge 1→1 1 | +0.007 ~ +0.024 | 0/8 | −0.018 ~ −0.008 | +0.045 ~ +0.095 |
| 검출 한계형 | 90% | MOCHI 6, MIMIR 1, Ridge 2→1 1 | −0.008 ~ +0.001 | 6/8 | −0.013 ~ −0.006 | −0.019 ~ +0.005 |

검출 한계형 규칙: 특징마다 검사 분할의 관측값 중 낮은 쪽 q 비율을 전부 가린다(`missingness.lod_mask`). 규칙이 결정적이어서 마스크는 하나이고, 표의 평균은 학습 시드 3개의 평균이다. 원래 빈 칸은 분위수 계산과 지표에서 뺐다.

### 5.4 칸 경로 사다리 (MCAR, 층 평균, 시드 짝 비교)

출처: `results/{current,ext}/lr_stage5c/cell_rate.tsv`. 원고 틀 Table IV, xlsx `T6_cell_ladder`.

- c1 < c0 (칸 경로 주의): 101 / 120 짝, 결측률 30% 이상에서는 92 / 96.
- c2 < c1 (내용 토큰): 54 / 120 짝.

| 항목 | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| c1 − c0 (평균) | -0.0076 | -0.0087 | -0.0057 | -0.0040 | -0.0040 | -0.0052 | -0.0013 | -0.0067 |
| c1 < c0 짝 수 | 13/15 | 14/15 | 13/15 | 13/15 | 14/15 | 12/15 | 8/15 | 14/15 |
| c2 − c1 (평균) | -0.0002 | 0.0018 | 0.0003 | 0.0009 | -0.0007 | 0.0022 | -0.0009 | 0.0002 |
| c2 < c1 짝 수 | 7/15 | 3/15 | 7/15 | 5/15 | 11/15 | 4/15 | 8/15 | 9/15 |

### 5.5 NMF 채널 7-arm 제거실험

출처: `results/{current,ext}/final_ctl_<암종>/eval_summary.tsv`, 검출 한계형은 `results/ext/final_ctl_lod_<암종>/`. 원고 틀 Table V, xlsx `T7_*`, `E3_ablation_3mech`.

| 항목 | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| 블록: arm 최대 − 최소 | 0.003 | 0.004 | 0.004 | 0.001 | 0.003 | 0.003 | 0.006 | 0.003 |
| MCAR 30% resid − ctl_base (Average) | +0.002 | −0.002 | −0.001 | +0.002 | +0.002 | +0.001 | −0.002 | +0.000 |
| MCAR 30% resid − ctl_base (Protein) | +0.000 | −0.001 | −0.003 | +0.003 | −0.000 | −0.001 | −0.004 | −0.002 |
| MCAR 30% resid − ctl_base (RNA) | +0.002 | −0.001 | +0.000 | −0.001 | +0.003 | +0.001 | −0.003 | +0.002 |
| MCAR 30% resid − ctl_base (Methylation) | +0.003 | −0.002 | −0.001 | +0.004 | +0.003 | +0.003 | −0.001 | +0.002 |
| 순위 MNAR 30% resid − ctl_base (Average) | −0.016 | −0.020 | −0.017 | −0.015 | −0.017 | −0.020 | −0.020 | −0.013 |
| 순위 MNAR 30% resid − ctl_base (Protein) | +0.000 | −0.002 | +0.003 | +0.001 | +0.000 | −0.002 | −0.003 | −0.002 |
| 순위 MNAR 30% resid − ctl_base (RNA) | −0.021 | −0.021 | −0.026 | −0.019 | −0.020 | −0.020 | −0.026 | −0.011 |
| 순위 MNAR 30% resid − ctl_base (Methylation) | −0.028 | −0.038 | −0.027 | −0.026 | −0.030 | −0.038 | −0.029 | −0.025 |
| 검출 한계형 30% resid − ctl_base (Average) | −0.020 | −0.028 | −0.025 | −0.024 | −0.029 | −0.031 | −0.030 | −0.010 |
| 검출 한계형 30% resid − ctl_base (Protein) | +0.017 | +0.010 | +0.010 | +0.012 | +0.016 | +0.010 | +0.008 | +0.009 |
| 검출 한계형 30% resid − ctl_base (RNA) | −0.039 | −0.038 | −0.047 | −0.030 | −0.043 | −0.030 | −0.046 | −0.015 |
| 검출 한계형 30% resid − ctl_base (Methylation) | −0.039 | −0.056 | −0.039 | −0.055 | −0.061 | −0.073 | −0.053 | −0.025 |

검증 분할에서의 잔차 확인(MCAR/순위 MNAR)은 xlsx `T14_val_residual`에 있다 (`final_val_<암종>/`).

### 5.6 계수 예측 상관 (대상 층을 뺀 상태, 성분 20개 평균)

출처: `results/ext/final_wcorr/<암종>.tsv` (`eval_wcorr.py`). 원고 틀 Table VI, xlsx `E4_wcorr_summary`, `E4b_wcorr_by_seed`.

| 모형, 분할 (세 층·시드 평균) | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| MOCHI w/o NMF residual, 검사 분할 | 0.701 | 0.692 | 0.645 | 0.622 | 0.664 | 0.612 | 0.598 | 0.670 |
| MOCHI w/o NMF residual, 학습 분할 | 0.895 | 0.929 | 0.922 | 0.848 | 0.898 | 0.921 | 0.885 | 0.874 |
| MOCHI, 검사 분할 | 0.629 | 0.600 | 0.585 | 0.548 | 0.622 | 0.560 | 0.582 | 0.630 |
| MOCHI, 학습 분할 | 0.823 | 0.854 | 0.829 | 0.657 | 0.837 | 0.831 | 0.844 | 0.846 |

| 검사 분할, 여덟 암종 평균 | Protein | RNA | Methylation |
|---|---|---|---|
| MOCHI w/o NMF residual | 0.491 | 0.712 | 0.748 |
| MOCHI | 0.425 | 0.671 | 0.687 |

SAC 원고의 0.74–0.83은 학습 배치(층 탈락과 칸 가림이 적용된 상태)에서 잰 값이어서 위 학습 분할 값과 조건이 다르다. 그 값은 이번에 다시 계산하지 않았다.

### 5.7 OmicsNMF, OmiTrans (저자 코드, 기본 설정)

출처: 학습 `results/ext/official/<암종>/` (`train_official.py`), 평가 `results/ext/final_official_<암종>/`, `final_official_lod_<암종>/`. BRCA는 `results/current/final_bench_brca/`. xlsx `E5_official_block`, `E6_official_cell30`.

| Cohort | Method | Protein | RNA | Methylation | Average |
|---|---|---|---|---|---|
| BRCA | OmiTrans | 0.911 | 0.877 | 0.824 | 0.871 |
| BRCA | OmicsNMF | 0.973 | 0.892 | 0.839 | 0.901 |
| BRCA | Ridge 1→1 | 0.87 | 0.838 | 0.794 | 0.834 |
| LUAD | OmiTrans | 0.945 | 0.936 | 0.803 | 0.894 |
| LUAD | OmicsNMF | 1.023 | 0.968 | 0.838 | 0.943 |
| LUAD | Ridge 1→1 | 0.895 | 0.901 | 0.765 | 0.853 |
| KIRC | OmiTrans | 0.97 | 0.9 | 0.873 | 0.914 |
| KIRC | OmicsNMF | 1.148 | 0.989 | 0.895 | 1.011 |
| KIRC | Ridge 1→1 | 0.922 | 0.871 | 0.833 | 0.875 |
| LGG | OmiTrans | 0.895 | 0.819 | 0.73 | 0.815 |
| LGG | OmicsNMF | 0.941 | 0.841 | 0.745 | 0.843 |
| LGG | Ridge 1→1 | 0.832 | 0.775 | 0.72 | 0.776 |
| BLCA | OmiTrans | 0.981 | 0.878 | 0.818 | 0.892 |
| BLCA | OmicsNMF | 1.035 | 0.908 | 0.842 | 0.928 |
| BLCA | Ridge 1→1 | 0.938 | 0.837 | 0.775 | 0.85 |
| HNSC | OmiTrans | 1.0 | 0.886 | 0.864 | 0.917 |
| HNSC | OmicsNMF | 1.064 | 0.914 | 0.883 | 0.954 |
| HNSC | Ridge 1→1 | 0.967 | 0.84 | 0.831 | 0.879 |
| STAD | OmiTrans | 1.011 | 0.939 | 0.791 | 0.914 |
| STAD | OmicsNMF | 1.085 | 0.971 | 0.817 | 0.958 |
| STAD | Ridge 1→1 | 0.973 | 0.906 | 0.763 | 0.881 |
| THCA | OmiTrans | 0.883 | 0.822 | 0.879 | 0.862 |
| THCA | OmicsNMF | 0.94 | 0.86 | 0.868 | 0.889 |
| THCA | Ridge 1→1 | 0.838 | 0.78 | 0.846 | 0.821 |

학습 소요 시간(두 방법 합계, 초): LUAD 194, KIRC 175, LGG 244, BLCA 189, HNSC 199, STAD 184, THCA 198.

### 5.8 학습 환자 수 곡선 (블록, 블록 경로 모형)

출처: `results/{current,ext}/final_nsweep_<암종>/eval_summary.tsv`. 원고 틀 Fig. 5, xlsx `T9_nsweep`.

| 학습 환자 수 | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| n100 | 0.881 | 0.895 | 0.895 | 0.808 | 0.878 | 0.911 | 0.900 | 0.844 |
| n200 | 0.855 | 0.852 | 0.867 | 0.790 | 0.848 | 0.892 | 0.874 | 0.826 |
| n300 | 0.840 | – | – | – | – | – | – | – |
| full | 0.830 | 0.845 | 0.862 | 0.780 | 0.843 | 0.884 | 0.867 | 0.813 |

### 5.9 생물학 보존 (보간 RNA)

출처: `results/{current,ext}/final_amp_<암종>/amplitude.tsv`, `final_bio_<암종>/`. 원고 틀 Table VII, xlsx `T10`, `T11`.

| 경로 점수 Spearman 상관 | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| Ridge 2→1 | 0.717 | 0.725 | 0.662 | 0.700 | 0.696 | 0.566 | 0.666 | 0.743 |
| MIMIR | 0.710 | 0.728 | 0.663 | 0.728 | 0.711 | 0.616 | 0.699 | 0.756 |
| MOCHI w/o NMF residual | 0.687 | 0.731 | 0.645 | 0.680 | 0.691 | 0.576 | 0.644 | 0.727 |
| MOCHI | 0.676 | 0.723 | 0.626 | 0.650 | 0.688 | 0.515 | 0.633 | 0.706 |

| 경로 점수 SD 비율 | BRCA | LUAD | KIRC | LGG | BLCA | HNSC | STAD | THCA |
|---|---|---|---|---|---|---|---|---|
| Ridge 2→1 | 0.756 | 0.605 | 0.636 | 0.694 | 0.717 | 0.668 | 0.532 | 0.678 |
| MIMIR | 0.801 | 0.704 | 0.714 | 0.771 | 0.779 | 0.731 | 0.574 | 0.735 |
| MOCHI w/o NMF residual | 0.788 | 0.699 | 0.720 | 0.795 | 0.776 | 0.738 | 0.546 | 0.768 |
| MOCHI | 0.890 | 0.782 | 0.806 | 0.869 | 0.842 | 0.810 | 0.633 | 0.878 |

### 5.10 임상 과제 (보간 RNA)

출처: `results/{current,ext}/final_down_<암종>/downstream_auc.tsv`, `final_surv_<암종>/survival.tsv` (보류 환자 = 검증 + 검사). 원고 틀 Table VIII, xlsx `T12`, `T13`.

| Measure | Cohort | Task | Oracle | Mean | Ridge 2→1 | MIMIR | MOCHI |
|---|---|---|---|---|---|---|---|
| AUROC | BRCA | ER status (94/124) | 0.897 | 0.500 | 0.912 | 0.916 | 0.913 |
|  | BRCA | HER2 status (25/118) | 0.774 | 0.500 | 0.760 | 0.760 | 0.757 |
|  | BRCA | Basal-like (24/144) | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 |
|  | BRCA | Luminal A/B (45/104) | 0.939 | 0.500 | 0.858 | 0.867 | 0.851 |
|  | BRCA | Stage III+ (60/189) | 0.646 | 0.500 | 0.632 | 0.654 | 0.645 |
|  | LUAD | Stage III+ (18/94) | 0.497 | 0.500 | 0.546 | 0.542 | 0.549 |
|  | KIRC | Stage III+ (36/88) | 0.704 | 0.500 | 0.767 | 0.740 | 0.725 |
|  | LGG | no stage variable | – | – | – | – | – |
|  | BLCA | Stage III+ (65/102) | 0.765 | 0.500 | 0.807 | 0.838 | 0.835 |
|  | HNSC | Stage III+ (74/93) | 0.591 | 0.500 | 0.661 | 0.659 | 0.664 |
|  | STAD | Stage III+ (48/86) | 0.598 | 0.500 | 0.630 | 0.595 | 0.619 |
|  | THCA | Stage III+ (33/113) | 0.677 | 0.500 | 0.678 | 0.695 | 0.640 |
| C-index | BRCA | Overall survival (25 events) | 0.677 | 0.632 | 0.643 | 0.657 | 0.645 |
|  | LUAD | Overall survival (37 events) | 0.582 | 0.524 | 0.579 | 0.582 | 0.590 |
|  | KIRC | Overall survival (32 events) | 0.643 | 0.594 | 0.604 | 0.614 | 0.612 |
|  | LGG | Overall survival (32 events) | 0.810 | 0.810 | 0.805 | 0.808 | 0.804 |
|  | BLCA | Overall survival (45 events) | 0.601 | 0.509 | 0.597 | 0.592 | 0.602 |
|  | HNSC | Overall survival (48 events) | 0.600 | 0.535 | 0.596 | 0.611 | 0.626 |
|  | STAD | Overall survival (42 events) | 0.624 | 0.583 | 0.629 | 0.629 | 0.619 |
|  | THCA | Overall survival (9 events) | 0.515 | 0.618 | 0.489 | 0.462 | 0.471 |

### 5.11 MIMIR 분할 누수 확인 (새 암종)

출처: `results/ext/mimir_fixed/leak_check.tsv` (`scripts/check_mimir_split_ext.py`).

| cohort | n_train | n_val | n_test | phase2_train_equals_split_train | phase2_val_equals_split_val | train_x_val | train_x_test | val_x_test | old_rule_train_x_val | old_rule_train_x_test | leak_fixed_marker |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lgg | 300 | 64 | 65 | True | True | 0 | 0 | 0 | 44 | 50 | True |
| blca | 236 | 50 | 52 | True | True | 0 | 0 | 0 | 39 | 36 | True |
| hnsc | 242 | 52 | 53 | True | True | 0 | 0 | 0 | 44 | 38 | True |
| stad | 207 | 44 | 45 | True | True | 0 | 0 | 0 | 31 | 37 | True |
| thca | 262 | 56 | 57 | True | True | 0 | 0 | 0 | 41 | 37 | True |

### 5.12 암종을 짝으로 한 검정 (MOCHI 대 MIMIR)

출처: 5.1–5.3과 같은 결과 파일, 계산은 `stage_g_data.paired_raw`. xlsx `G5_paired_MOCHI_vs_MIMIR`. 12월 28일에 추가했고 새로 돌린 실험은 없다.

단위는 암종(n = 8)이다. 조건(기전 × 결측률)마다 암종별 층 평균 z-RMSE(세 시드 평균)를 짝지어 모형 − MIMIR의 차이를 0과 비교했다. 음수면 모형이 낮다. 구간은 t 분포(자유도 7) 95% 구간, 검정은 양측 짝 t 검정과 정확 Wilcoxon 부호순위 검정이다. Holm 보정은 모형별로 16개 조건에 대해 했다. 암종이 8개면 Wilcoxon의 양측 p는 0.008(= 2/256)보다 작아질 수 없고, 그래서 Holm 보정 뒤에는 0.125 아래로 내려가지 않는다.

| Model | Mechanism | Missing rate | Cohorts | Mean difference (model − MIMIR) | 95% CI | Cohorts with model lower | Paired t-test p | Holm-adjusted p (t-test) | Wilcoxon signed-rank p (exact) | Holm-adjusted p (Wilcoxon) |
|---|---|---|---|---|---|---|---|---|---|---|
| MOCHI | Block | – | 8 | +0.0093 | +0.0020 to +0.0166 | 1 | 0.020 | 0.079 | 0.016 | 0.125 |
| MOCHI | MCAR | 10% | 8 | −0.0008 | −0.0031 to +0.0014 | 5 | 0.411 | 0.822 | 0.547 | 0.625 |
| MOCHI | MCAR | 30% | 8 | −0.0155 | −0.0178 to −0.0132 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | MCAR | 50% | 8 | −0.0237 | −0.0260 to −0.0213 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | MCAR | 70% | 8 | −0.0215 | −0.0246 to −0.0185 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | MCAR | 90% | 8 | −0.0093 | −0.0120 to −0.0066 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 10% | 8 | +0.0076 | +0.0048 to +0.0104 | 0 | <0.001 | 0.003 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 30% | 8 | −0.0085 | −0.0110 to −0.0060 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 50% | 8 | −0.0102 | −0.0132 to −0.0073 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 70% | 8 | −0.0070 | −0.0101 to −0.0040 | 8 | 0.001 | 0.007 | 0.008 | 0.125 |
| MOCHI | Rank-based MNAR | 90% | 8 | −0.0091 | −0.0114 to −0.0068 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Detection-limit MNAR | 10% | 8 | −0.0325 | −0.0372 to −0.0277 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI | Detection-limit MNAR | 30% | 8 | −0.0024 | −0.0100 to +0.0052 | 6 | 0.477 | 0.822 | 0.312 | 0.625 |
| MOCHI | Detection-limit MNAR | 50% | 8 | +0.0128 | +0.0054 to +0.0202 | 0 | 0.005 | 0.024 | 0.008 | 0.125 |
| MOCHI | Detection-limit MNAR | 70% | 8 | +0.0118 | +0.0063 to +0.0172 | 0 | 0.001 | 0.008 | 0.008 | 0.125 |
| MOCHI | Detection-limit MNAR | 90% | 8 | −0.0025 | −0.0051 to +0.0001 | 6 | 0.055 | 0.164 | 0.078 | 0.234 |
| MOCHI w/o NMF residual | Block | – | 8 | +0.0025 | −0.0005 to +0.0055 | 2 | 0.089 | 0.316 | 0.109 | 0.328 |
| MOCHI w/o NMF residual | MCAR | 10% | 8 | +0.0004 | −0.0026 to +0.0034 | 5 | 0.737 | 1.000 | 0.945 | 1.000 |
| MOCHI w/o NMF residual | MCAR | 30% | 8 | −0.0153 | −0.0179 to −0.0126 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | MCAR | 50% | 8 | −0.0240 | −0.0260 to −0.0220 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | MCAR | 70% | 8 | −0.0230 | −0.0247 to −0.0214 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | MCAR | 90% | 8 | −0.0116 | −0.0134 to −0.0097 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Rank-based MNAR | 10% | 8 | +0.0065 | +0.0036 to +0.0094 | 0 | 0.001 | 0.005 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Rank-based MNAR | 30% | 8 | +0.0023 | −0.0004 to +0.0050 | 2 | 0.079 | 0.316 | 0.078 | 0.312 |
| MOCHI w/o NMF residual | Rank-based MNAR | 50% | 8 | +0.0059 | +0.0042 to +0.0077 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Rank-based MNAR | 70% | 8 | +0.0082 | +0.0065 to +0.0099 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Rank-based MNAR | 90% | 8 | +0.0000 | −0.0015 to +0.0015 | 4 | 0.990 | 1.000 | 0.945 | 1.000 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 10% | 8 | −0.0196 | −0.0243 to −0.0149 | 8 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 30% | 8 | +0.0119 | +0.0069 to +0.0170 | 0 | <0.001 | 0.005 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 50% | 8 | +0.0257 | +0.0206 to +0.0307 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 70% | 8 | +0.0258 | +0.0225 to +0.0292 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |
| MOCHI w/o NMF residual | Detection-limit MNAR | 90% | 8 | +0.0072 | +0.0054 to +0.0090 | 0 | <0.001 | <0.001 | 0.008 | 0.125 |


## 6. 기존 표와의 대조

`paper/final/MOCHI_results_tables.xlsx`(세 암종, 비교군은 시드 0 단일 실행)의 각 시트 행이 `paper/final_ext/MOCHI_results_tables_ext.xlsx`의 같은 시트에 글자 그대로 있는지 센 결과다 (`paper/final_ext/check_old_tables.tsv`). 새 엑셀은 확률적 비교군이 세 시드 평균이라 벤치마크 시트(T1–T5)에서 그 값이 든 행이 달라진다. 넷째 열은 그 네 방법의 값을 지우고 다시 센 것으로, 0이면 나머지 값이 모두 그대로라는 뜻이다.

| Sheet | Rows in paper/final | Rows that differ | Rows that differ outside MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans | Compared |
|---|---|---|---|---|
| T1_block_zRMSE | 15 | 13 | 0 | rows |
| T1_block_numeric | 15 | 12 | 0 | rows |
| T2_cell30_zRMSE | 27 | 24 | 0 | rows |
| T3_cell_rate_curve | 33 | 30 | 0 | rows |
| T4_block_raw_metrics | 72 | 24 | 0 | rows |
| T5_fusion_contribution | 33 | 30 | 0 | rows |
| T6_cell_ladder | 18 | 0 | 0 | rows |
| T7_nmf_ablation_block | 15 | 0 | 0 | rows |
| T7b_nmf_ablation_cell30 | 9 | 0 | 0 | rows |
| T8_nmf_ablation_biology | 24 | 0 | 0 | rows |
| T9_nsweep | 13 | 0 | 0 | rows |
| T10_biology_amplitude | 25 | 0 | 0 | rows |
| T11_biology_full | 66 | 0 | 0 | rows |
| T12_downstream_AUROC | 24 | 0 | 0 | rows |
| T13_survival_Cindex | 27 | 0 | 0 | rows |
| T14_val_residual | 27 | 0 | 0 | rows |
| S_MIMIR_leak | 11 | 0 | 0 | rows |
| Data_cohorts | 6 | 0 | 0 | rows |

코드 수정 뒤의 회귀 확인: `eval_final_bench.py`에 기전 선택 인자를 넣은 뒤 LGG의 잔차 모형(시드 0)을 MCAR/순위 MNAR 30%로 다시 평가해 `results/ext/final_c3_lgg/eval_raw.tsv`와 비교했고, 48행의 z-RMSE 차이 최댓값은 0이었다.

## 7. 실행하지 않은 것과 이유

처음 보고서(12월 21일)에서 실행 안 함으로 적었다가 단계 G(12월 22일)에서 실행한 항목은 그렇게 표시했다. 수치는 `EXT_REPORT_ADD.md`.

- OmicsNMF·OmiTrans: 여덟 암종 모두 실행함.
- OmicsNMF·OmiTrans의 하이퍼파라미터 탐색: 단계 G에서 실행함(방법당 9점 격자, 검증 z-RMSE로 선택, 선택한 설정으로 시드 3개). 본문 표(1–6절)의 값은 저자 기본 설정이고, 탐색 후 값은 `EXT_REPORT_ADD.md` 3절에 있다.
- OmicsNMF의 THCA 첫 실행은 실패했다(`results/ext/logs/train_official_thca.log`, timing.tsv에 FAIL로 남김). 학습 환자 262명을 32명씩 나누면 마지막 배치가 6명이라 성분 10개짜리 배치 NMF가 만들어지지 않았다. `official_wrap.py`에서 성분 수보다 작은 자투리 배치를 건너뛰게 고친 뒤 다시 돌렸다. 다른 일곱 암종은 자투리 배치가 모두 10명 이상이라 이 수정의 영향이 없다(재실행하지 않음).
- 비교군(MOCHI 외)의 학습 시드 3개: 단계 G에서 실행함(MIMIR, PIMMS-DAE, OmicsNMF, OmiTrans의 시드 1, 2 추가). 1–6절의 벤치마크 값에 세 시드 평균으로 반영했다. 생물학 보존, 임상 과제의 MIMIR는 시드 0 하나다.
- 검출 한계형의 마스크 시드 3개: 해당 없음. 규칙이 결정적이라 마스크가 하나다.
- 검출 한계형의 다른 정의(층 전체 분위수, 학습 분할 기준값, 확률적 경계): 단계 G에서 실행함. 확률적 경계의 잡음 크기는 0.5 하나만 돌렸다.
- 검출 한계형의 검증 분할 평가: 실행 안 함. 설계안에 없었다.
- LGG 병기 과제: 실행 불가. Xena 임상 행렬에 병기 변수가 없다. 단계 G에서 조직학적 등급(G3 대 G2) 과제로 대신 평가했다.
- 생물학 보존, 하위과제, 생존 분석을 MIMIR 시드 1, 2로 반복하는 일: 실행 안 함. 단계 G의 추가 시드는 벤치마크만 평가했다.
- `paper/final/`(세 암종 문서와 엑셀)의 비교군 값을 세 시드 평균으로 바꾸는 일: 하지 않았다. 그 폴더는 시드 0 단일 실행 그대로다.
- 탐색 후 OmicsNMF가 MNAR 두 기전에서 기본 설정보다 나빠진 원인 확인: 실행 안 함.
- SAC 원고의 학습 배치 계수 상관(0.74–0.83) 재계산: 실행 안 함. 학습·검사 분할 값으로 대체했다.
- 원고 틀 Word 파일의 조판 확인(PDF 변환): 실행 안 함. 서버에 LibreOffice가 없다. python-docx로 문단, 표, 그림 수만 확인했다.
- `paper/final/`의 기존 그림 교체, 푸시: 하지 않았다.

## 8. 해석 (수치와 분리)

아래는 확인하지 않은 추정이다.

- 검출 한계형에서 30–70% 구간에 Ridge와 OmicsNMF가 앞서는 것은, 한 특징의 낮은 값이 예외 없이 가려지면 같은 층의 남은 값에 낮은 쪽 단서가 없어지고 다른 층에서 직접 예측하는 방법이 유리해지기 때문일 수 있다. 원인을 가르는 실험은 하지 않았다. OmicsNMF는 블록과 MCAR에서 가장 약한 축인데 이 기전에서만 앞서므로, 예측값이 전반적으로 낮게 치우쳐 낮은 값만 가려진 평가에서 유리했을 가능성도 있다. 예측 편향은 재 보지 않았다.
- 잔차가 블록에서 손해이고 MNAR 칸에서 이득인 것은, 잔차가 예측 계수로 만든 저랭크 성분을 더해 평균 쪽으로 줄어든 값을 되돌리기 때문으로 보인다. 경로 SD 비율이 올라가는 것과 방향이 같다.
- 검사 분할의 계수 상관이 학습 분할보다 뚜렷이 낮으므로, 계수 머리의 출력을 성분 수준 해석의 근거로 쓰려면 주장을 낮춰야 한다고 본다.
- 블록에서 LGG의 잔차 손해가 큰 것은 시드 하나의 영향일 수 있다(시드 SD가 가장 큼). 시드를 늘려 보지는 않았다.

## 9. 산출물

- `paper/final_ext/MOCHI_JBHI_manuscript_ext_261228.docx`: `MOCHI_JBHI_manuscript_frame_261218.docx`와 같은 구성에 여덟 암종 결과와 단계 G 결과(비교군 세 시드 평균의 본문 표와 그림, IV-I절, Table VIII의 LGG 등급 행, 보충 표 S14–S17, 암종 짝 검정 문단과 보충 표 S18)를 채운 원고 틀. 노란 표시는 저자 결정이 필요한 메모. 본문에 고정해 쓴 주장은 빌드할 때 결과 파일과 자동 대조한다. `MOCHI_JBHI_manuscript_ext_261227.docx`는 암종 짝 검정을 넣기 전 판, `MOCHI_JBHI_manuscript_ext_261221.docx`는 단계 G 반영 전 판이다.
- `paper/final_ext/MOCHI_results_tables_ext.xlsx`: 여덟 암종 통합 표 + 새 실험 시트 E1–E6 + 단계 G 시트 G1–G4, G_long, 암종 짝 검정 시트 G5. `tables_md/`에 같은 표의 md.
- `paper/final_ext/EXT_REPORT_ADD.md`: 단계 G 보고서. `stage_g_long.tsv`는 그 긴 표.
- `paper/final_ext/figures/`: fig2_block, fig3_cell_mcar_mnar, fig4_cell_detection_limit, fig5_nsweep, fig6_size_vs_error, figS_cell_ladder (PNG 600 dpi + PDF).
- `paper/final_ext/all8/`: `make_tables.py`를 여덟 암종으로 돌린 원본. `tables_md/new5_only/`: 새 다섯 암종만의 초기 표.
- 코드: `missingness.py`(lod_mask), `eval_final_bench.py`(--mechanisms), `eval_wcorr.py`, `scripts/eval_final.sh`(lod), `scripts/run_stage_e.sh`, `scripts/run_stage_g.sh`, `scripts/select_official_grid.py`, `scripts/merge_baseline_seeds.py`, `scripts/check_mimir_split_ext.py`, `paper/final/paper_figs.py`, `paper/final_ext/*.py`.

## 10. 결정이 필요한 사항

1. 주 모형. 12월 20일에 잔차 포함 모형으로 정했지만, 블록에서는 잔차 없는 쪽이 여덟 암종 모두에서 같거나 낮다 (차이 +0.000 ~ +0.025). 틀 문서(12월 18일)는 잔차 없는 모형을 주 모형으로 적고 있었다.
2. 검출 한계형 결과를 본문에 넣을 범위. 30–70%에서 MOCHI가 Ridge에 뒤진다.
3. 계수 예측 상관을 근거로 한 해석 가능성 주장의 수위.
4. 그림 폭. 여러 암종을 나란히 놓은 그림은 두 단 폭(7.16 in) 기준이다.
5. OmicsNMF·OmiTrans를 본문 표에 기본 설정으로 둘지 탐색 후 값으로 바꿀지. 지금은 기본 설정이 본문, 탐색 후 값이 민감도 분석이다. 탐색 후 값을 쓰면 검출 한계형 30–70%의 최저 방법이 OmicsNMF에서 Ridge로 바뀐다.
6. `paper/final/`의 세 암종 문서도 세 시드 평균으로 맞출지.
