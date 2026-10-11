# 연구 설계 점검과 최종 실험 체크리스트 (타깃: IEEE JBHI)

작성일 2026-10-11. 저장소 `mochi_code/`, 브랜치 `cursor/final-eval-jbhi`
(`origin/cursor/fix-runbook-commands-a549` 위에 작업).
서버: RTX A6000 ×2, torch 2.5.1+cu121, 가상환경 `/home/dyan/nmf/.nmf`.

---

## 1. 지금 설계가 무엇인지 (코드 기준)

| 항목 | 내용 |
|---|---|
| 데이터 | TCGA BRCA / LUAD / KIRC 원발종양(01), RNA(STAR TPM, train 분산 top-2000) · 450K 메틸화(β, top-5000) · RPPA 단백질(487) 세 오믹스 교집합. 표본 BRCA 631(441/94/96), LUAD 319(223/47/49), KIRC 291(203/43/45). 전처리·z-점수·특징선택은 train에서만 |
| 모형 | NMF-Transformer MOCHI (`models_nmf_tf.py`): 오믹스별 선형 AE → 공유 좌표(d=128) 평균 융합(블록 경로) / Transformer 융합(칸 경로) → 타깃 디코더. 고정 NMF 사전(k=20)에서 얻은 계수 W 를 보조 토큰·보조 손실(λ_w)·출력단 정규화(λ_nmf)로 쓴다. 적대 손실은 끔(gan_to_mse=0) |
| 두 결측 체제 | 블록(한 오믹스 통째 결측, LOO 번역)과 칸(관측 칸 일부 결측, 자기 은닉 ω=10 + 융합 혼합) |
| 중심 실험 | (a) 7-arm 제거실험 `lr_ctl`(ctl_base, w0, nmf0, lw0_nmf0, none, resid, resid_nmf0) — NMF 사전지식 채널을 하나씩 끈다. (b) 5안 사다리 `lr_stage5`(s0–s3)·칸 사다리 `lr_stage5c`(c0–c2). (c) 비교군 mean/KNN/softImpute/Ridge/TOBMI/PIMMS-DAE/OmicsNMF/OmiTrans/MIMIR. (d) 생물학 보존(경로 진폭·군집·차등발현), 하위과제 AUROC, 생존 C-index |
| 원고 초안 | `paper/manuscript_draft_ko.md`(8월 18일) — 지금 코드와 다른 옛 GAN 모형·PAM50 38명 코호트 기준이라 **본문 수치 전부 폐기 대상** |

---

## 2. JBHI 심사 기준에 비춘 평가

JBHI(IEEE J. Biomedical and Health Informatics)의 방법 논문은 보통 다음을 요구한다.
(1) 최신 비교군 대비 분명한 우위 또는 분명히 새로운 능력, (2) 여러 데이터셋·반복 시드·신뢰구간,
(3) 임상/생물학적 유용성 입증, (4) 제거실험으로 기여 요소의 분리, (5) 재현 가능한 코드·데이터.

(2)(5)는 이미 갖춰져 있다. 문제는 (1)(3)(4)다. 서버에 있는 결과를 그대로 읽으면 다음과 같다.

### 2.1 정확도 — 서버의 기존 표에서는 공식 MIMIR 에게 모든 조건에서 졌다

BRCA test, 가린 칸 z-RMSE(낮을수록 좋음, 1.0 = 평균 찍기). 출처 `results/current/gate_nmf_tf_h/eval_summary.tsv`, `gate_mcar_mnar/eval_summary.tsv`.

**이 표의 MIMIR 열은 누수된 숫자다. 인용하지 않는다.** RNA 블록 0.697, 블록 평균으로 읽히기 쉬운 0.715, MCAR 0.635 는 모두 폐기 값이다. 수정 MIMIR 의 BRCA 블록 평균은 **0.830**, RNA 블록은 **0.781** 이다(아래 표). 논문과 이후 메모는 `MOCHI_results_tables.xlsx` 만 본다.

| 조건 | MIMIR(기존 표) | MOCHI(NMF-TF) | Ridge-2to1 | OmiTrans | mean |
|---|---|---|---|---|---|
| 블록 methyl | 0.720 | 0.819 | 0.797 | 0.819 | 0.986 |
| 블록 protein | 0.729 | 0.934 | 0.886 | 0.913 | 0.964 |
| 블록 rna | 0.697 | 0.823 | 0.772 | 0.876 | 1.007 |
| MCAR 30% 평균 | 0.635 | 0.675 | 0.854 | 0.886 | 0.985 |
| MNAR 30% 평균 | 0.643 | 0.690 | 0.793 | 0.815 | 0.916 |

이 표를 믿으면 MOCHI 는 블록에서 능형회귀에도 지고(methyl, protein) 단백질 블록은 사실상 평균 찍기다. 그런데 MIMIR 의 **train 오차(0.750)와 val 오차(0.767)가 거의 같다**는 점이 이상해서 추적했다.

#### ⚠ 발견: 기존 MIMIR 기준선은 test 를 학습에 썼다 (`mimir_wrap.py` 버그, 2026-10-11 수정)

MIMIR 공식 코드의 `MultiOmicDataset` 은 표본 ID 를 **정렬**해서 저장한다. 우리 래퍼는 train·val·test 를 이어붙인 뒤 `range(0, n_train)` 을 train 인덱스로 넘겼으므로, 실제로는 "정렬된 앞 441명"이 학습에 들어갔다. 확인 결과 BRCA 에서 MIMIR phase-2 학습 집합 441명 중 실제 train 은 312명이고 **val 68명·test 61명(test 의 64%)이 섞여 있었다.** phase-1 AE 는 train 만 썼지만 평가 대상인 공유 좌표·보간 경로가 누수 상태였다. ID 로 위치를 찾도록 고치고 세 암종을 재학습했다(`results/current/mimir_fixed/`, 이후 `results/current/mimir*` 로 교체).

누수를 없앤 MIMIR 와 MOCHI(칸 사다리 c1, 시드 0) 의 test 비교:

| 암종 | 방법 | 블록 P | 블록 R | 블록 M | 블록 평균 | MCAR 30% |
|---|---|---|---|---|---|---|
| BRCA | MIMIR(누수) | 0.729 | 0.697 | 0.720 | 0.715 | 0.638 |
| BRCA | **MIMIR(수정)** | 0.911 | 0.781 | 0.798 | 0.830 | 0.682 |
| BRCA | MOCHI | 0.914 | 0.793 | 0.797 | 0.835 | **0.667** |
| LUAD | MIMIR(수정) | 0.924 | 0.829 | 0.791 | 0.848 | 0.696 |
| LUAD | MOCHI | 0.913 | 0.834 | 0.787 | 0.845 | **0.686** |
| KIRC | MIMIR(수정) | 0.950 | 0.808 | 0.845 | 0.868 | 0.727 |
| KIRC | MOCHI | 0.930 | 0.822 | 0.846 | 0.866 | **0.718** |

결론이 바뀐다. **블록 결측에서는 MOCHI ≈ MIMIR(세 암종 모두 ±0.005).** 이 한 시드 스냅샷의 칸 결측(MCAR 30 %)에서는 MOCHI 가 0.010–0.015 낫다. 최종 3시드 표에서는 그 우위가 MCAR 에 남고 MNAR 에서는 동률이거나 MIMIR 가 0.004–0.009 낮다. 블록에서는 Ridge 2→1 이 둘보다 0.01–0.02 낮다(§5.2). 단백질 블록이 0.91–0.95 인 것은 MIMIR 도 같으므로 모형 결함이 아니라 데이터의 한계(RPPA 487 특징, n≈200–440)다. 기존 표의 MIMIR 행(정확도·경로 진폭 ARI 0.586·하위과제)은 전부 무효이고, 이 프로젝트가 "정확도에서는 졌으니 생물학 쪽으로"라고 방향을 틀었던 근거도 사라진다.

- 칸 결측에서 MOCHI 의 이득 일부는 자기 AE 에서 온다(MCAR 30% MOCHI 0.703 대 AE-only 0.707, val). 융합의 순기여는 작다. 이건 표에 그대로 보고한다.

### 2.2 기여 요소의 효과가 전부 0 이다

- 7-arm(9월 단일 시드): BRCA val 블록 0.8939–0.8972. NMF 토큰·λ_w·λ_nmf 를 전부 꺼도 변화 없음.
- s0–s3 사다리: 분리·경로 배치·토큰이 표준편차 안(0.8813–0.8819).
- c0–c2 칸 사다리(3시드): 0.7120 → 0.7081 → 0.7080. 0.004 차이.
- 오늘 추가 진단(BRCA, 1시드, `results/current/diag_gap/`): λ_con 1.0 / d_model 256 / λ_loo 1.0 / 자기 재구성을 공유 좌표로 통과(`--recon_via_shared`, MIMIR 식) 를 바꿔도 블록 val 0.888 → 0.880–0.883. MLP AE 는 오히려 0.901. 즉 지금 구조는 이 데이터에서 이미 포화 상태이고, 남은 오차는 표본 수의 한계다(E2 n-sweep 으로 확인).

블록 번역과 MCAR 에서 "NMF 사전지식 + Transformer" 의 정확도 기여는 측정되지 않는다. 예외는 하나다. 저랭크 잔차는 MNAR 의 고차원 층(RNA, 메틸화)에서만 오차를 줄이고, MCAR 과 단백질에서는 움직이지 않는다. 검사 집합에서 읽은 패턴이라 검증 집합에서 확인했고(§5.4), 주 모형으로 올리지 않는다. 논문에는 "NMF 사전지식은 블록 정확도를 해치지 않으면서 성분 출력을 얹고, 비무작위 결측의 고차원 층에서만 정확도에 작동한다"로 쓴다.

### 2.3 생물학·임상 지표

- 경로 진폭 평가(BRCA, RNA 블록)의 기존 표(MIMIR ARI 0.586 > Ridge 0.497 > MOCHI 0.284)는 누수 MIMIR 기준이라 무효. E1·E6 에서 수정 MIMIR 로 다시 낸다.
- 생존(BRCA test, 사건 15건): 모든 방법 C=0.68–0.72, `mean` 대치도 0.70. 검정력이 없다. BRCA 만으로는 이 축을 쓸 수 없다. 오늘 LUAD·KIRC 생존표·임상행렬을 받아 두었다(사건 비율이 높아 판별이 된다). E8 은 세 암종으로 돌린다.

### 2.4 판정

**누수를 고친 뒤의 설계는 JBHI 에 투고 가능한 뼈대다.** 다만 서사를 바꿔야 한다.

| 심사 질문 | 수정 전 답 | 수정 후 답 |
|---|---|---|
| 최신 비교군(MIMIR)보다 나은가? | 모든 조건에서 진다 | 블록 동등, 칸 결측 일관 우위(소폭). 비선형 비교군(OmiTrans·OmicsNMF·PIMMS)보다는 분명히 낫다 |
| 제목 요소(NMF·Transformer)는 무엇을 하는가? | 아무것도 | 정확도에는 중립. 성분 수준 해석(계수 예측·경로 진폭)을 공짜로 얹는다 — 이 "중립"을 3시드로 증명하는 것이 제거실험의 역할 |
| 임상적 유용성은? | BRCA 15 사건으로 불가 | 하위과제 AUROC(BRCA 5과제, LUAD·KIRC Stage) + 생존 3암종 |
| 두 결측 체제를 한 모형으로? | 칸 경로가 학습조차 안 됐었음 | λ_cell 로 학습·선택, 결측률 0.1–0.9 곡선(E3) |

### 2.5 원고의 중심 주장 (권고)

1. **환자 200–440명에서 선형 능형 회귀는 두 심층 다중 오믹스 모형과 같거나 낫다.** 심층 모형이 값을 하는 곳은 오믹스 전체 번역이 아니라 칸 단위 보간이다. n-sweep(100→441명, 0.881→0.830, 정체 없음)이 이 순서를 표본 크기의 진술로 만든다. MIMIR 누수와 같은 종류의 기여다. "졌으니 변명"으로 쓰지 않는다.
2. **구조화 사전지식(NMF)은 블록·MCAR 정확도 비용 없이 해석 출력을 주고, MNAR 의 고차원 층에서만 정확도에 작동한다.** 7-arm 의 잔차 가지와 c3 의 검증 집합 확인이 그 조건이다. c3 는 주 모형이 아니다. 검사 집합에서 MIMIR 대비는 2/3 암종(BRCA −0.012, LUAD −0.008)이고 KIRC 는 동률(+0.001, ±0.007)이다.
3. **공정 비교의 함정** — 공식 MIMIR 코드의 정렬 버그로 생기는 분할 누수를 발견·수정했고, 누수가 결론을 뒤집음을 보인다(Supplementary 또는 Discussion 한 단락). 이건 분야에 유용한 경고다.
4. **한계를 데이터로** — 단백질 블록의 최선은 BRCA 0.870(Ridge 1→1)이고 LUAD·KIRC 는 0.90–0.92 다. n-sweep 은 전체 환자 수에서도 곡선이 내려가 표본 수가 병목임을 보인다.

보조 선택지(경로 B, 벤치마크 논문)는 1–4 가 약하게 나올 때의 대비책으로 남겨둔다.

---

## 3. 최종 실험 체크리스트

전부 test 분할, 마스크 시드 고정, GPU. ✅ 완료 / ⏳ 진행 / ⬜ 대기.

| # | 실험 | 명령/스크립트 | 산출물 | 논문 자리 | 상태 |
|---|---|---|---|---|---|
| E1 | 7-arm 제거실험 3암종×3시드 학습 + 경로진폭 평가 | `scripts/train_ablate_p0.sh`, `scripts/eval_final.sh ctl` | `results/current/lr_ctl/<arm>/<coh>_s<k>/`, `amp_*_s<k>/amplitude.tsv`, `final_ctl_<coh>/eval_summary.tsv`(test) | Table 5, S3, S4 | ✅ |
| E2 | 학습 환자 수 곡선 100/200/300/전체 ×3시드 | `scripts/train_nsweep.sh`, `scripts/eval_final.sh nsweep` | `results/current/lr_nsweep/`, `final_nsweep_<coh>/eval_summary.tsv`(test) | Table 6, Fig 4 | ✅ |
| E3 | 칸 사다리 c0–c2 결측률 0.1–0.9 짝지은 차이 | `scripts/eval_final.sh cell_rate` (`eval_cell_rate.py`) | `lr_stage5c/cell_rate.tsv` | Table 4, Fig 3 | ✅ |
| E4 | 최종 벤치마크(블록 + MCAR/MNAR 0.1–0.9 ×3 마스크시드), 3암종, MOCHI 3시드 vs mean/KNN/softImpute/Ridge/TOBMI/PIMMS/OmicsNMF/OmiTrans/MIMIR | `scripts/eval_final.sh bench` (`eval_final_bench.py`) | `results/current/final_bench_<coh>/eval_summary.tsv` | Table 1–3, S1, Fig 1–2 | ✅ |
| E5 | 단순 기준선 표(AE-only 포함) | E4 에 포함(`:AE-only` 행) | 동일 | Table S2 | ✅ |
| E6 | 생물학 보존(경로·환자구조·차등발현·교차오믹스) 최종모델 vs MIMIR/Ridge | `scripts/eval_final.sh clinical` (`eval_biology.py`, `eval_amplitude.py`) | `results/current/final_bio_<coh>/`, `final_amp_<coh>/` | Table 7, S5 | ✅ |
| E7 | 하위과제 AUROC(BRCA: ER/HER2/Basal/LumAB/Stage; LUAD·KIRC: Stage) | `scripts/eval_final.sh clinical` (`eval_downstream.py`) | `results/current/final_down_<coh>/downstream_auc.tsv` | Table 8 | ✅ |
| E8 | 생존 C-index 3암종(Cox on train PCA-15, test/heldout), MIMIR 포함 | `scripts/eval_final.sh clinical` (`eval_survival.py`) | `results/current/final_surv_<coh>/survival.tsv` | Table 9 | ✅ |
| E9 | 격차 진단(`--recon_via_shared` 등) | `results/current/diag_gap/run*.sh` | `diag_gap/*/train.log` | Discussion / 경로 결정 | ✅ |
| E10 | 보조 설정 MOCHI+NMF 잔차(c3 = c2 − aux_w_only) 3암종×3시드 학습·벤치·하위과제 | `scripts/train_c3.sh`, `scripts/eval_final.sh c3` (검증 집합은 `eval_final.sh val`) | `lr_stage5c/c3/`, `final_c3_<coh>/` | Table 1–3 보조 열 | ✅ |
| D1 | 결과 통합 엑셀 | `paper/final/make_tables.py` | `paper/final/MOCHI_results_tables.xlsx` | 보조자료 | ✅ |
| D2 | Methods·Results 한/영 docx | `paper/final/src/*.md` → `build_docs.py` | `paper/final/MOCHI_Methods_Results_{KO,EN}.{md,docx}` | 본문 | ✅ |

### 각 실험이 답하는 질문과 기대 결과

- E1: NMF 채널(토큰·λ_w·λ_nmf·저랭크 잔차)을 끄면 블록 오차·경로 진폭·군집 재현이 변하는가? 기대: 3시드 표준편차 안(= 기여 없음). 잔차 arm 은 진폭 비를 바꿀 수 있다.
- E2: 441명에서도 곡선이 가파른가? 기대: n100→n200→n300→full 에서 단조 감소, full 에서 아직 기울기 있음 → 표본 병목.
- E3: 칸 경로의 attention 이득이 결측률과 함께 커지는가? 기대: 짝지은 차이가 0.9 에서 커지면 기전 설명 가능, 평평하면 기각.
- E4/E5: 어느 방법이 어느 체제에서 이기는가? 기대: 블록 MIMIR > Ridge ≈ MOCHI; 칸 MIMIR > MOCHI ≈ AE-only > softImpute > KNN.
- E6: 채운 값이 경로·환자구조·차등발현을 보존하는가? 기대: MIMIR ≥ MOCHI, 전 방법이 진폭 수축.
- E7/E8: 임상 변수 예측·예후 보존. 기대: 블록 결측 후에도 oracle 대비 AUROC 손실 작음; 생존은 LUAD·KIRC 에서만 판별력.

---

## 4. 실행 순서 (오늘)

1. E1(GPU 0+1)과 E2(GPU 1) 동시 시작 — 16:06. E9 진단은 GPU 0 에서 사이사이.
2. E1 끝나면 E4 를 3암종 순서로, 이어 E3, E6, E7, E8.
3. 모든 tsv 를 D1 로 모으고 D2 작성.

---

## 5. 진단 결과 (E9) 와 최종 결과 요약

### 5.1 격차 진단 (BRCA, 시드 0, val 블록 z-RMSE; 기준 c0 = 0.888)

| 변경 | val 블록 | 비고 |
|---|---|---|
| λ_con 1.0 | 0.882 | |
| d_model 256 | 0.883 | |
| λ_con 1.0 + d_model 256 | 0.881 | |
| λ_con 1.0 + λ_loo 1.0 | 0.881 | |
| MLP 인코더/디코더 | 0.901 | 더 나쁨 |
| 자기 재구성을 공유 좌표로 통과(`--recon_via_shared`) | 0.883 | MIMIR 식 경로 |
| 위 + λ_con 1.0 + d_model 256 + split | 0.880 | |

어떤 변경도 0.01 이상 움직이지 않는다. 격차의 진짜 원인은 §2.1 의 MIMIR 분할 누수였고, 누수를 고치면 MOCHI ≈ MIMIR 다. 하이퍼파라미터는 현 설정을 유지한다.

### 5.2 최종 결과 한 줄 요약 (test, 3 시드; 자세한 수치는 `MOCHI_results_tables.xlsx`)

| 축 | 결과 | 논문 서술 |
|---|---|---|
| 블록 번역 | Ridge 2→1 (0.818/0.836/0.856) < MIMIR (0.830/0.848/0.868) ≈ MOCHI (0.836/0.844/0.868). BRCA 에서 Ridge−MOCHI = 0.018, 시드 SD 0.012. MOCHI−MIMIR = 0.006 은 SD 안 | 발견으로 쓴다. "이 표본 크기에서 선형 능형 회귀가 두 심층 모형과 같거나 낫고, 심층 모형은 칸 보간에서 값을 한다." n-sweep 이 근거 |
| 칸 MCAR | MOCHI 가 30–90 % 전 구간·3암종에서 최저 (30 %: 0.665/0.686/0.710 대 MIMIR 0.680/0.698/0.721) | 주 기여 1 |
| 칸 MNAR | 주 모형 MOCHI ≈ MIMIR (BRCA 동률, LUAD·KIRC 는 MIMIR 가 0.004–0.009 낮음). c3 대 MIMIR 는 2/3: BRCA 0.674±0.003 대 0.686, LUAD 0.688±0.003 대 0.696, **KIRC 0.707±0.007 대 0.706 동률**. 잔차의 이득은 MCAR 에서 0, MNAR 의 RNA·메틸화에서만 | 기전 발견. c3 를 주 모형으로 올리지 않음. "3암종 모두 우위"는 표가 기각 |
| 칸 사다리 | c1−c0 가 40/45, 결측률↑ 효과↑; c2−c1 = 0 | attention 경로 배치가 값을 함, 내용 토큰은 아님 |
| 융합 기여 | MOCHI − AE-only: MCAR −0.003~−0.009, MNAR −0.008~−0.023 | 칸 이득의 대부분은 자기 AE, 융합은 MNAR 고결측에서 의미 |
| NMF 7-arm | 블록 ±0.003 (null); MNAR 에서 잔차 arm −0.016~−0.021; 진폭 비 0.999(resid) 대 0.926(none) | "정확도 비용 0 + 성분 출력 + MNAR 이득" |
| n-sweep | 100→441 명: 0.881→0.830, 정체 없음 | 표본 병목, 심층 모형이 더 큰 코호트에서 이득 |
| 생물학 | pathway_r Ridge 0.717 / MIMIR 0.710 / MOCHI 0.687 (BRCA); ARI 0.47–0.50; 진폭 비 MOCHI 0.79 vs Ridge 0.76 | 동등, 우월 아님 |
| 하위과제 | 모든 보간법이 oracle 신뢰구간 안 (ER 0.92, Basal 1.0, HER2 0.75–0.80, LumAB 0.84–0.89) | 임상 신호 보존 |
| 생존 | RNA 보간 시 mean 0.632/0.524/0.594 → MOCHI 0.652/0.584/0.615 (heldout), 완전관측 −0.03 이내 | 예후 보존; 방법 간 차이 없음 |
| MIMIR 누수 | 블록 0.715→0.830, MCAR30 0.638→0.682 | Discussion/Supp 경고 |

### 5.3 JBHI 투고 최종 판정

투고 가능. 다만 제목·초록은 "MIMIR 를 이긴다"가 아니라 **"하나의 모형으로 두 결측 체제를 다루며, 칸 결측에서 최상위이고 블록에서 동등하며, NMF 성분 층이 정확도 비용 없이 해석 출력과 MNAR 강건성을 준다"** 로 써야 한다. 심사에서 반드시 나올 질문 셋과 답:

1. *Ridge 가 블록에서 더 낫지 않나?* — 그렇다. BRCA 에서 0.018 이고 시드 표준편차 0.012 밖이다. 변명이 아니라 결과로 쓴다. 이 표본 크기에서 선형 능형 회귀가 두 심층 모형과 같거나 낫고, 심층 모형이 값을 하는 곳은 칸 보간이다. n-sweep 이 곡선은 아직 내려간다고 보여 준다.
2. *NMF·Transformer 가 실제로 뭘 하나?* — 블록 정확도에는 아무것도(표 5). 칸 경로의 attention 은 결측률과 함께 오차를 줄인다(표 4). 저랭크 잔차는 MCAR 에서 무효이고 MNAR 의 RNA·메틸화에서만 작동한다(표 S7, 검증 집합에서 재현). 내용 토큰은 효과 없음을 그대로 적는다. 잔차를 주 모형으로 바꾸지 않는다.
3. *임상적 효용은?* — 표 8·9. 모든 보간법이 비슷하므로 "MOCHI 가 임상적으로 우월"이라고는 쓰지 않는다.

### 5.4 c3 검증 집합 확인 (2026-10-11, `results/current/final_val_<coh>/`)

c2(전체 모형)와 c3(잔차)와 수정 MIMIR 를 검증 분할에서 다시 평가했다. 조기 종료 기준은 검증 MCAR 칸 오차이고 MNAR 은 선택에 쓰이지 않았다.

MNAR 30 %, 잔차 − 전체 모형 (음수면 잔차가 낫다):

| 암종 | 평균 | 단백질 | RNA | 메틸화 |
|---|---:|---:|---:|---:|
| BRCA | −0.011 | +0.001 | −0.013 | −0.022 |
| LUAD | −0.012 | −0.004 | −0.011 | −0.022 |
| KIRC | −0.010 | −0.001 | −0.014 | −0.015 |

MCAR 30 % 평균은 −0.001 / −0.001 / +0.002. 다른 MCAR 결측률(0.1, 0.5, 0.7, 0.9)도 ±0.005 안이다.

MIMIR 대비(검증, MNAR 30 % 평균)는 BRCA −0.011, LUAD −0.004, KIRC −0.004 다. 세 암종에서 MIMIR 를 이긴다는 문장은 검증 집합도 지지하지 않는다. 지지하는 것은 "잔차는 MCAR 에서 무효, MNAR 의 고차원 층에서 전체 모형 대비 약 0.01"이다. 이 크기로 주 모형을 바꾸지 않는다.
