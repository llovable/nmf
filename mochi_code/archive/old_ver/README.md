5안과 다섯 arm 평가가 부르지 않는 옛 진입점이다. 지우지 않고 여기로 옮겼다.

- `models_v6.py`, `train_v6.py` — 게이트 잔차 모형(v7). `compare_gate.load_v7`만 불러 옛 체크포인트를 읽는다.
- `eval_attention.py`, `eval_cohort.py`, `eval_mutual.py`, `eval_shared.py` — 공유잠재·어텐션·코호트 탐색 스크립트.
- `evaluate_imputation.py` — 가린 칸 채점. 지금 채점은 `eval_amplitude.py`다.
- `train_mimir.py`, `train_official.py` — 비교군 학습 진입점. 래퍼(`mimir_wrap.py`, `official_wrap.py`)는 평가가 아직 쓰므로 루트에 두었다.
- `run_brca_eval.sh` — `/workspace/mochi_code`와 은퇴한 `lr_brca_hybrid`를 가리킨다.

이 폴더에서 직접 실행하면 루트의 모듈을 못 찾는다. `mochi_code`를 작업 디렉터리로 두고 `PYTHONPATH=.`를 붙여 실행한다.
