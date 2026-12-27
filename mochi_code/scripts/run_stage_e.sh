#!/usr/bin/env bash
# 확장 실험 단계 E. tmux 안에서 돌린다:  tmux new -s mochi_e 'GPU=1 bash scripts/run_stage_e.sh'
#   1) 계수 예측 상관 (test · train 분할), 여덟 암종, c2·c3 × 시드 3      → results/ext/final_wcorr/<coh>.tsv
#   2) OmicsNMF · OmiTrans 공식 코드·기본 설정 학습 ($OFF_COHORTS)          → results/ext/official/<coh>/
#   3) 그 체크포인트를 기존과 같은 마스크로 평가 (블록·MCAR·MNAR, 검출 한계) → results/ext/final_official{,_lod}_<coh>/
# 단계별 소요 시간은 results/ext/logs/timing.tsv 에 쌓인다. 이미 끝난 단계는 건너뛴다.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
source "${MOCHI_VENV:-$ROOT/../.nmf/bin/activate}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
GPU="${GPU:-1}"; EXT=results/ext; LOG=$EXT/logs; mkdir -p "$LOG"
OFF_COHORTS="${OFF_COHORTS:-luad kirc lgg}"
STEPS="${STEPS:-wcorr official official_eval}"
root_of() { case "$1" in brca|luad|kirc) echo results/current ;; *) echo results/ext ;; esac; }
step() {  # step <이름> <암종> <명령…>
  local name=$1 coh=$2; shift 2
  local log="$LOG/${name}_${coh}.log" t0=$SECONDS
  echo "$(date) >>> $name $coh"
  if "$@" > "$log" 2>&1; then st=ok; else st=FAIL; fi
  printf '%s\t%s\t0 1 2\t%s\t%s\n' "$name" "$coh" "$((SECONDS - t0))" "$st" >> "$LOG/timing.tsv"
  echo "$(date) <<< $name $coh $((SECONDS - t0))s $st"
}
for s in $STEPS; do
  case "$s" in
    wcorr)
      for coh in brca luad kirc lgg blca hnsc stad thca; do
        [[ -f $EXT/final_wcorr/$coh.tsv ]] && { echo "skip wcorr $coh"; continue; }
        R=$(root_of "$coh"); runs=()
        for sd in 0 1 2; do runs+=("MOCHI=$R/lr_stage5c/c2/${coh}_s$sd/nmf_tf_best.ckpt" "MOCHI-resid=$R/lr_stage5c/c3/${coh}_s$sd/nmf_tf_best.ckpt"); done
        step eval_wcorr "$coh" python -u eval_wcorr.py --data_dir "processed_data/gate_$coh" --cohort "$coh" \
          --runs "${runs[@]}" --gpu "$GPU" --out "$EXT/final_wcorr/$coh.tsv"
      done ;;
    official)
      for coh in $OFF_COHORTS; do
        out=$EXT/official/$coh
        [[ -f $out/metrics.tsv ]] && { echo "skip official $coh"; continue; }
        step train_official "$coh" python -u train_official.py --data_dir "processed_data/gate_$coh" --save_dir "$out" --gpu "$GPU"
      done ;;
    official_eval)
      for coh in $OFF_COHORTS; do
        off=$EXT/official/$coh
        [[ -f $off/metrics.tsv ]] || { echo "no official ckpt for $coh"; continue; }
        [[ -f $EXT/final_official_$coh/eval_summary.tsv ]] || step eval_official "$coh" python -u eval_final_bench.py \
          --data_dir "processed_data/gate_$coh" --split test --official_dir "$off" --skip_slow \
          --mechanisms block mcar mnar --gpu "$GPU" --out_dir "$EXT/final_official_$coh"
        [[ -f $EXT/final_official_lod_$coh/eval_summary.tsv ]] || step eval_official_lod "$coh" python -u eval_final_bench.py \
          --data_dir "processed_data/gate_$coh" --split test --official_dir "$off" --skip_slow \
          --mechanisms lod --mask_seeds 0 --gpu "$GPU" --out_dir "$EXT/final_official_lod_$coh"
      done ;;
  esac
done
echo "$(date) STAGE E DONE"
