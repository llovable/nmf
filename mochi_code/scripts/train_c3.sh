#!/usr/bin/env bash
# c3 = c2 + 저랭크 NMF 잔차 (--aux_w_only 만 뺀다). 표 1–3 의 "MOCHI + NMF 잔차" 열과
# 표 S7 의 잔차 모형이다. 검사 집합 제거실험(7-arm 의 resid)을 본 뒤에 추가한 설정이라
# 주 모형이 아니다. 시드 s 의 1단계 AE 는 c0 와 공유한다 (train_stage5c.sh 를 먼저).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RES="${RES:-$ROOT/results/current/lr_stage5c}"
PY="${PY:-python3}"
GPU="${GPU:-0}"
COHORTS="${COHORTS:-brca luad kirc}"
SEEDS="${SEEDS:-0 1 2}"
cd "$ROOT"
VENV="${MOCHI_VENV:-$ROOT/../.nmf/bin/activate}"
# shellcheck disable=SC1091
[[ -f "$VENV" ]] && source "$VENV"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8

"$PY" - <<'PYCHK'
import sys
try:
    import torch
except ImportError:
    sys.exit("torch 없음")
if not torch.cuda.is_available():
    sys.exit(f"CUDA 없음 (torch {torch.__version__}). CPU로는 돌리지 않는다.")
print(f"cuda {torch.cuda.get_device_name(0)}")
PYCHK

# train_stage5c.sh 의 COMMON 에서 --aux_w_only 만 빠지고 c2 의 --content_tokens 가 붙는다.
COMMON=(--gpu "$GPU" --gamma_nonneg --w_head_act softplus --gan_to_mse 0
        --w_from_others --lambda_w 2.0 --lambda_nmf 0 --detach_w_head
        --split_latent --block_mean --lambda_cell 1.0 --select_on cell --content_tokens)

for coh in $COHORTS; do
  DATA="$ROOT/processed_data/gate_$coh"
  [[ -f "$DATA/rna.train.tsv" ]] || { echo "skip $coh: $DATA 없음"; continue; }
  for sd in $SEEDS; do
    AE="$RES/c0/${coh}_s${sd}/ae_phase1.pt"
    [[ -f "$AE" ]] || { echo "phase1 AE 없음: $AE (scripts/train_stage5c.sh 먼저)"; exit 1; }
    dir="$RES/c3/${coh}_s${sd}"
    [[ -f "$dir/nmf_tf_best.ckpt" ]] && { echo "skip c3 $coh seed$sd"; continue; }
    mkdir -p "$dir"
    echo "$(date) ===== c3 $coh seed=$sd gpu=$GPU ====="
    "$PY" -u train_nmf_tf.py "${COMMON[@]}" --ae_ckpt "$AE" \
      --data_dir "$DATA" --save_dir "$dir" --seed "$sd" 2>&1 | tee "$dir/train.log"
  done
done
echo "$(date) C3 TRAIN DONE"
