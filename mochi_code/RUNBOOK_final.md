# 재현 절차 — 최종 표·그림·원고

이 문서의 명령만으로 `paper/final/` 의 표(0–9, S1–S7)·그림·원고를 다시 만들 수 있다.
한 번에 돌리려면 `bash scripts/reproduce_all.sh` 이고, 아래는 그 안의 단계다.
모든 경로는 `mochi_code/` 기준이다. 결과(`results/`)와 전처리 행렬(`processed_data/`)은
gitignore 라 저장소에 없다.

## 0. 환경

```bash
cd nmf
python3 -m venv .nmf && source .nmf/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121   # NVIDIA GPU 필수 (학습)
pip install -r requirements.txt
cd mochi_code && python tests/test_patches.py        # 마지막 줄 "모든 검증 통과"
```

최종 표는 RTX A6000 두 장, torch 2.5.1+cu121, Python 3.9 에서 만들었다. 학습 스크립트는
CUDA 가 없으면 멈춘다. 평가는 CPU 로도 돌지만 느리다.

## 1. 데이터와 비교군 코드

```bash
bash scripts/fetch_baselines.sh                      # baselines/{MIMIR,OmicsNMF,OmiTrans} (커밋 고정)
for c in BRCA LUAD KIRC; do bash scripts/fetch_xena_cohort.sh $c; done
```

`fetch_xena_cohort.sh` 는 UCSC Xena GDC 허브에서 STAR-TPM·RPPA·450k 와 임상·생존 파일,
Hallmark v2023.2, 프로브맵을 받고 `prepare_gate_data.py` 로 `processed_data/gate_<coh>/` 를 만든다
(원발 종양, 세 오믹스 교집합, 70/15/15 분할 시드 42, 분산 상위 유전자 2000·CpG 5000 은 train 에서만 선택).
결과: BRCA 441/94/96, LUAD 223/47/49, KIRC 203/43/45.

## 2. 학습

| 스크립트 | 만드는 것 | 표 |
|---|---|---|
| `scripts/train_baselines.sh` | `results/current/mimir_fixed/<coh>/shared_best.pt` (누수 수정 MIMIR, 세 암종), `results/current/official/{omicsnmf,omitrans}/` (BRCA) | 1–3, 7–9, S6 |
| `scripts/train_stage5c.sh` | `lr_stage5c/{c0,c1,c2}/<coh>_s{0,1,2}/` — **c2 가 주 모형(MOCHI)**, c1 = noTok, c0 = meanCell. 시드 s 의 1단계 AE 를 세 단계가 공유 | 1–4 |
| `scripts/train_c3.sh` | `lr_stage5c/c3/` — c2 + 저랭크 NMF 잔차. 검사 집합 제거실험을 본 뒤 추가한 보조 설정, 주 모형이 아니다 | 1–3 보조 열, S7 |
| `scripts/train_ablate_p0.sh` | `lr_ctl/{ctl_base,w0,nmf0,lw0_nmf0,none,resid,resid_nmf0}/<coh>_s{0,1,2}/` 와 경로 진폭 `amp_<coh>_s<k>/amplitude.tsv` | 5, S3, S4 |
| `scripts/train_nsweep.sh` | `lr_nsweep/{n100,n200,n300,full}/<coh>_s{0,1,2}/` | 6 |

주 모형(c2)의 플래그는 `train_stage5c.sh` 의 `COMMON` + `--content_tokens` 이다:
`--gamma_nonneg --w_head_act softplus --gan_to_mse 0 --aux_w_only --w_from_others --lambda_w 2.0
--lambda_nmf 0 --detach_w_head --split_latent --block_mean --lambda_cell 1.0 --select_on cell`.
GAN 과 출력단 NMF 정규화는 꺼져 있고, 저랭크 잔차는 `--aux_w_only` 로 꺼져 있다. 조기 종료는
검증 집합의 30 % MCAR 칸 오차다.

`scripts/train_stage5.sh`(s0–s3) 는 본문 2 절에서 "블록 번역에는 어텐션 이득이 없었다" 고 인용한
앞선 사다리다. 표에는 들어가지 않으므로 재현에 필수는 아니다.

## 3. 평가

```bash
bash scripts/eval_final.sh all          # 또는 bench | c3 | val | ctl | nsweep | cell_rate | clinical
```

| 단계 | 스크립트가 부르는 것 | 산출물 | 표 |
|---|---|---|---|
| bench | `eval_final_bench.py --split test` (c2·c1·c0·none·ctl_base × 3 시드, MIMIR, 공식 모델, Ridge·TOBMI·KNN·softImpute·PIMMS) | `final_bench_<coh>/eval_summary.tsv` | 1, 2, 3, S1, S2 |
| c3 | 같은 평가, c3 만 (`--skip_slow`) | `final_c3_<coh>/` | 1–3 "+NMF 잔차" |
| val | `--split val`, c2·c3·MIMIR | `final_val_<coh>/` | S7 |
| ctl | 7-arm × 3 시드, 30 % × 마스크 시드 3 | `final_ctl_<coh>/` | 5, S3 |
| nsweep | n100/n200/n300/full × 3 시드 | `final_nsweep_<coh>/` | 6 |
| cell_rate | `eval_cell_rate.py` c0/c1/c2 짝지은 차이, 결측률 0.1–0.9 | `lr_stage5c/cell_rate.tsv` | 4 |
| clinical | `eval_downstream.py`, `eval_survival.py`, `eval_biology.py`, `eval_amplitude.py` (c2·c1·none·c3 × 3 시드, MIMIR, Ridge, TOBMI; BRCA 는 공식 모델도) | `final_{down,surv,bio,amp}_<coh>/` | 7, 8, 9, S5 |

평가는 `OMP/OPENBLAS/MKL_NUM_THREADS=8` 로 돈다. 풀어 두면 softImpute 의 SVD 가 코어를 전부 잡아
수십 배 느려진다.

## 4. 표·그림·원고

```bash
python paper/final/make_tables.py      # MOCHI_results_tables.xlsx (README 시트에 본문 표 번호 ↔ 시트명), tables_md/, figures/
python paper/final/build_docs.py       # src/methods_results_{en,ko}.md 의 {{표}} 를 채워 docx·md
```

원고의 원본은 `paper/final/src/` 다. `MOCHI_Methods_Results_{EN,KO}.{md,docx}` 는 생성물이다.
설계 검토와 실험 체크리스트는 `paper/final/01_design_review_and_checklist.md` 에 있다.

## 5. 알아둘 것

- **MIMIR 분할 누수.** 공식 `MultiOmicDataset` 은 표본 ID 를 정렬한다. 위치 인덱스로 분할을 넘기면
  BRCA 검사 환자 96 명 중 61 명이 MIMIR 2 단계 학습에 들어간다. `mimir_wrap.train_mimir` 는 ID 로
  위치를 찾고 assertion 으로 분리를 보장한다(표 S6). 누수된 옛 숫자(BRCA 블록 평균 0.715, RNA 0.697)는
  인용하지 않는다. 수정 값은 0.830, 0.781 이다.
- **c3 는 주 모형이 아니다.** 검사 집합 제거실험을 본 뒤 만든 설정이라 검증 집합에서 같은 비교를
  반복했고(표 S7), 잔차는 MCAR 에서 무효, MNAR 의 RNA·메틸화에서만 약 0.01 낮춘다. MIMIR 대비는
  2/3 암종이고 KIRC 는 동률이다.
- 평가 스크립트의 기본 `--runs` 는 c2 시드 0 하나다. 표를 만든 조합은 `scripts/eval_final.sh` 에 있다.
