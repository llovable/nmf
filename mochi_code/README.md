# mochi_code

MOCHI: TCGA 다중 오믹스의 블록 결측(오믹스 하나가 통째로 없음)과 칸 결측(MCAR/MNAR)을 한 모형으로
채우는 NMF-Transformer. 세 암종(BRCA, LUAD, KIRC)에서 MIMIR·OmicsNMF·OmiTrans·PIMMS-DAE·Ridge·TOBMI·
KNN·softImpute 와 비교한다. 재현 절차는 `RUNBOOK_final.md`, 한 번에 돌리려면 `scripts/reproduce_all.sh`.

## 파일

| 파일 | 역할 |
|---|---|
| `prepare_gate_data.py` | TCGA 원자료 → 원발 종양 교집합, 70/15/15 분할, train 기준 특징 선택·z 점수 |
| `models_nmf_tf.py` | 모형. 오믹스별 선형 AE, 공유/전용 분리, 고정 NMF 사전·성분 토큰, 블록 경로(평균)·칸 경로(Transformer), 계수 머리, 선택적 저랭크 잔차 |
| `models_shared.py`, `models.py` | 모형이 쓰는 손실·마스킹 함수와 (꺼져 있는) 조건부 critic |
| `train_nmf_tf.py` | 학습. 1단계 마스크 AE(`train_shared.pretrain_aes`) → 2단계 복합 손실. 플래그 조합은 `scripts/train_*.sh` |
| `train_gate.py` | `TripleSplitDataset` 과 NMF 사전(`build_nmf_basis`) |
| `train_mimir.py`, `mimir_wrap.py` | 공식 MIMIR 를 같은 분할에서 학습·추론. 분할 누수를 고친 래퍼 |
| `train_official.py`, `official_wrap.py` | 공식 OmicsNMF·OmiTrans 1→1 (BRCA) |
| `pimms_wrap.py`, `baselines_self.py`, `missingness.py` | PIMMS-DAE, KNN·softImpute, MCAR/MNAR/블록 마스크 |
| `eval_common.py` | 평가 공통 상수·지표(z-RMSE 등) |
| `eval_final_bench.py` | 블록·MCAR·MNAR 벤치마크 (표 1–3, 5, 6, S1–S3, S7) |
| `eval_cell_rate.py` | 칸 사다리 c0/c1/c2 의 짝지은 차이 (표 4) |
| `eval_downstream.py`, `eval_survival.py` | 하위과제 AUROC (표 8), 생존 C-index (표 9) |
| `eval_biology.py`, `eval_amplitude.py` | 생물학 보존·경로 진폭 (표 7, S4, S5) |
| `paper/final/make_tables.py`, `build_docs.py` | 결과 tsv → 엑셀·표·그림 → 원고 docx |
| `tests/test_patches.py` | 데이터 없이 도는 검증. `python tests/test_patches.py` |

## 폴더

```
scripts/            데이터 받기, 학습, 평가 스크립트 (RUNBOOK_final.md 순서)
paper/final/        원고 원본(src/), 생성된 표·그림·docx, 설계 검토·체크리스트
processed_data/     전처리 행렬과 임상 파일 (gitignore)
results/current/    체크포인트와 평가 tsv (gitignore)
../baselines/       공식 MIMIR·OmicsNMF·OmiTrans 클론 (gitignore, scripts/fetch_baselines.sh)
```

## 최종 모형이 읽는 체크포인트

`results/current/lr_stage5c/c2/<coh>_s{0,1,2}/nmf_tf_best.ckpt` 가 본문의 MOCHI 다.
`c1`(noTok), `c0`(meanCell), `c3`(+NMF 잔차, 보조), `lr_ctl/<arm>/`(7-arm), `lr_nsweep/`(환자 수 곡선),
`mimir_fixed/<coh>/shared_best.pt`(MIMIR), `official/`(OmicsNMF·OmiTrans) 를 `scripts/eval_final.sh` 가 읽는다.
