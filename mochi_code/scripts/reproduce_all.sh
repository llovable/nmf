#!/usr/bin/env bash
# 최종 표·그림·원고를 처음부터 다시 만든다. 각 단계는 산출물이 있으면 건너뛴다.
# GPU 한 장 기준 학습 약 3–4시간, 평가 약 1시간. 순서는 RUNBOOK_final.md 와 같다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
S=scripts
export GPU="${GPU:-0}"

bash $S/fetch_baselines.sh
for c in BRCA LUAD KIRC; do bash $S/fetch_xena_cohort.sh "$c"; done

bash $S/train_baselines.sh          # MIMIR (3 암종), OmicsNMF·OmiTrans (BRCA)
bash $S/train_stage5c.sh            # c0 → c1 → c2 (주 모형), 시드 0–2
bash $S/train_c3.sh                 # c2 + NMF 잔차 (보조)
bash $S/train_ablate_p0.sh          # 7-arm 제거실험 + 경로 진폭 (표 S4; MIMIR 가 있어야 진폭 평가가 돈다)
bash $S/train_nsweep.sh             # 학습 환자 수 곡선

bash $S/eval_final.sh all

VENV="${MOCHI_VENV:-$ROOT/../.nmf/bin/activate}"
# shellcheck disable=SC1091
[[ -f "$VENV" ]] && source "$VENV"
python paper/final/make_tables.py   # MOCHI_results_tables.xlsx, tables_md/, figures/
python paper/final/build_docs.py    # MOCHI_Methods_Results_{EN,KO}.{md,docx}
echo "$(date) REPRODUCE DONE"
