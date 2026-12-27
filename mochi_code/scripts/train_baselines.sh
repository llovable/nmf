#!/usr/bin/env bash
# 학습이 필요한 비교군 두 가지.
#   MIMIR (공식 Noble-Lab 코드, 누수 수정 래퍼)  → results/current/mimir_fixed/<coh>/shared_best.pt  (세 암종)
#   OmicsNMF · OmiTrans (공식 코드, 1→1)           → results/current/official/{omicsnmf,omitrans}/*.ckpt (BRCA 만)
# 먼저 scripts/fetch_baselines.sh 로 baselines/ 를 받아야 한다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
GPU="${GPU:-0}"
COHORTS="${COHORTS:-brca luad kirc}"
cd "$ROOT"
VENV="${MOCHI_VENV:-$ROOT/../.nmf/bin/activate}"
# shellcheck disable=SC1091
[[ -f "$VENV" ]] && source "$VENV"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8

for coh in $COHORTS; do
  out="${MIMIR_ROOT:-results/current/mimir_fixed}/$coh"
  if [[ -f "$out/shared_best.pt" ]]; then echo "skip MIMIR $coh"; continue; fi
  echo "$(date) ===== MIMIR $coh ====="
  mkdir -p "$out"
  "$PY" -u train_mimir.py --cohort "$coh" --save_dir "$out" --gpu "$GPU" 2>&1 | tee "$out/train.log"
done

if [[ " $COHORTS " == *" brca "* ]]; then
  out="results/current/official"
  if [[ -f "$out/omitrans/rna_to_methyl.ckpt" && -f "$out/omicsnmf/rna_to_methyl.ckpt" ]]; then
    echo "skip official (BRCA)"
  else
    echo "$(date) ===== OmicsNMF / OmiTrans (BRCA) ====="
    mkdir -p "$out"
    "$PY" -u train_official.py --gpu "$GPU" 2>&1 | tee "$out/train.log"
  fi
fi
echo "$(date) BASELINES DONE"
