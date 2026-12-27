#!/usr/bin/env bash
# 확장 실험 단계 G (2026-12-22). tmux 안에서 돌린다.
#   seeds   : 비교군 학습 시드 1·2 (MIMIR, OmicsNMF·OmiTrans 기본 설정, PIMMS-DAE) 학습과 평가
#             → results/ext/seeds/{mimir,official}/<coh>_s<k>/, results/ext/seeds/final_bseed_<coh>_s<k>/
#             시드 0 은 기존 실행(final_bench, final_official 등)이다.
#   lodvar  : 검출 한계형의 다른 정의 세 가지 (lod_global, lod_train, lod_soft), 모든 방법
#             → results/ext/final_lodvar_<coh>/
#   grid    : OmicsNMF·OmiTrans 격자 (각 9개 설정, 시드 0, 에폭 상한 300, 검증 z-RMSE 조기 종료)
#             → results/ext/official_grid/<coh>/<설정>/      ($JOBS 개 암종을 동시에 돈다)
#   tuned   : 쌍마다 검증 z-RMSE 최저 설정을 골라 시드 1·2 를 더 학습하고 세 시드를 평가
#             → results/ext/official_tuned/<coh>_s<k>/, results/ext/final_tuned_<coh>_s<k>/
#   grade   : LGG 등급(G3 대 G2) 하위과제 → results/ext/final_down_grade_lgg/
# 검사 분할은 선택에 쓰지 않는다. MOCHI 의 체크포인트와 설정은 건드리지 않는다.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
source "${MOCHI_VENV:-$ROOT/../.nmf/bin/activate}"
export PYTHONUNBUFFERED=1
TH="${TH:-8}"; export OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
GPU="${GPU:-1}"; EXT=results/ext; LOG=$EXT/logs; mkdir -p "$LOG"
COHORTS="${COHORTS:-brca luad kirc lgg blca hnsc stad thca}"
BSEEDS="${BSEEDS:-1 2}"
JOBS="${JOBS:-8}"
ALLMECH="block mcar mnar lod lod_global lod_train lod_soft"
ONMF_LR="5e-5 2e-4 1e-3"; ONMF_M="0.1 1 10"
OT_LR="5e-5 2e-4 1e-3";   OT_LAMBDA="10 100 1000"
root_of() { case "$1" in brca|luad|kirc) echo results/current ;; *) echo results/ext ;; esac; }
off_of()  { case "$1" in brca) echo results/current/official ;; *) echo "$EXT/official/$1" ;; esac; }
step() {  # step <이름> <꼬리표> <명령…>
  local name=$1 tag=$2; shift 2
  local log="$LOG/${name}_${tag}.log" t0=$SECONDS st
  echo "$(date) >>> $name $tag"
  if "$@" > "$log" 2>&1; then st=ok; else st=FAIL; fi
  printf '%s\t%s\t-\t%s\t%s\n' "$name" "$tag" "$((SECONDS - t0))" "$st" >> "$LOG/timing.tsv"
  echo "$(date) <<< $name $tag $((SECONDS - t0))s $st"
}
grid_one() {  # 한 암종의 격자 18개를 차례로
  local coh=$1 g=$EXT/official_grid/$1 d
  for lr in $ONMF_LR; do for M in $ONMF_M; do
    d=$g/onmf_lr${lr}_M${M}
    [[ -f $d/metrics.tsv ]] || step grid_onmf "${coh}_lr${lr}_M${M}" python -u train_official.py \
      --data_dir "processed_data/gate_$coh" --save_dir "$d" --which omicsnmf --seed 0 \
      --epochs_onmf 300 --onmf_lr "$lr" --onmf_M "$M" --gpu "$GPU"
  done; done
  for lr in $OT_LR; do for lam in $OT_LAMBDA; do
    d=$g/ot_lr${lr}_lam${lam}
    [[ -f $d/metrics.tsv ]] || step grid_ot "${coh}_lr${lr}_lam${lam}" python -u train_official.py \
      --data_dir "processed_data/gate_$coh" --save_dir "$d" --which omitrans --seed 0 \
      --epochs_ot 300 --ot_lr "$lr" --ot_lambda "$lam" --gpu "$GPU"
  done; done
}
for s in "$@"; do
  case "$s" in
    seeds)
      for coh in $COHORTS; do for k in $BSEEDS; do
        mi=$EXT/seeds/mimir/${coh}_s$k; of=$EXT/seeds/official/${coh}_s$k
        [[ -f $mi/shared_best.pt ]] || step seed_mimir "${coh}_s$k" python -u train_mimir.py --cohort "$coh" \
          --data_dir "processed_data/gate_$coh" --save_dir "$mi" --seed "$k" --gpu "$GPU"
        [[ -f $of/metrics.tsv ]] || step seed_official "${coh}_s$k" python -u train_official.py \
          --data_dir "processed_data/gate_$coh" --save_dir "$of" --seed "$k" --gpu "$GPU"
        out=$EXT/seeds/final_bseed_${coh}_s$k
        # shellcheck disable=SC2086
        [[ -f $out/eval_summary.tsv ]] || step seed_eval "${coh}_s$k" python -u eval_final_bench.py \
          --data_dir "processed_data/gate_$coh" --split test --mimir_dir "$mi" --official_dir "$of" \
          --skip_slow --with_pimms --baseline_seed "$k" --mechanisms $ALLMECH --gpu "$GPU" --out_dir "$out"
      done; done ;;
    lodvar)
      for coh in $COHORTS; do
        R=$(root_of "$coh"); runs=()
        for sd in 0 1 2; do
          runs+=("MOCHI=$R/lr_stage5c/c2/${coh}_s$sd/nmf_tf_best.ckpt" "MOCHI-noTok=$R/lr_stage5c/c1/${coh}_s$sd/nmf_tf_best.ckpt"
                 "MOCHI-meanCell=$R/lr_stage5c/c0/${coh}_s$sd/nmf_tf_best.ckpt"
                 "MOCHI-noNMF=$R/lr_ctl/none/${coh}_s$sd/nmf_tf_best.ckpt"
                 "MOCHI-ctlBase=$R/lr_ctl/ctl_base/${coh}_s$sd/nmf_tf_best.ckpt"
                 "MOCHI-resid=$R/lr_stage5c/c3/${coh}_s$sd/nmf_tf_best.ckpt")
        done
        out=$EXT/final_lodvar_$coh
        [[ -f $out/eval_summary.tsv ]] || step eval_lodvar "$coh" python -u eval_final_bench.py \
          --data_dir "processed_data/gate_$coh" --split test --runs "${runs[@]}" \
          --mimir_dir "$R/mimir_fixed/$coh" --official_dir "$(off_of "$coh")" \
          --mechanisms lod_global lod_train lod_soft --gpu "$GPU" --out_dir "$out"
      done ;;
    grid)
      n=0
      for coh in $COHORTS; do
        grid_one "$coh" & n=$((n + 1))
        if (( n % JOBS == 0 )); then wait; fi
      done; wait ;;
    tuned)
      step tuned_select all python -u scripts/select_official_grid.py --cohorts $COHORTS
      for coh in $COHORTS; do
        cfg=$EXT/official_tuned/$coh.cfg.json
        [[ -f $cfg ]] || { echo "no cfg for $coh"; continue; }
        for k in 0 1 2; do
          of=$EXT/official_tuned/${coh}_s$k
          [[ -f $of/metrics.tsv || $k == 0 ]] || step tuned_train "${coh}_s$k" python -u train_official.py \
            --data_dir "processed_data/gate_$coh" --save_dir "$of" --seed "$k" --cfg "$cfg" \
            --epochs_onmf 300 --epochs_ot 300 --gpu "$GPU"
          out=$EXT/final_tuned_${coh}_s$k
          # shellcheck disable=SC2086
          [[ -f $out/eval_summary.tsv ]] || step tuned_eval "${coh}_s$k" python -u eval_final_bench.py \
            --data_dir "processed_data/gate_$coh" --split test --official_dir "$of" --skip_slow \
            --baseline_seed "$k" --mechanisms $ALLMECH --gpu "$GPU" --out_dir "$out"
        done
      done ;;
    grade)
      coh=lgg; R=$EXT; runs=()
      for sd in 0 1 2; do
        runs+=("MOCHI-s$sd=$R/lr_stage5c/c2/${coh}_s$sd/nmf_tf_best.ckpt" "MOCHI-noTok-s$sd=$R/lr_stage5c/c1/${coh}_s$sd/nmf_tf_best.ckpt"
               "MOCHI-noNMF-s$sd=$R/lr_ctl/none/${coh}_s$sd/nmf_tf_best.ckpt"
               "MOCHI-resid-s$sd=$R/lr_stage5c/c3/${coh}_s$sd/nmf_tf_best.ckpt")
      done
      step eval_grade lgg python -u eval_downstream.py --data_dir processed_data/gate_lgg \
        --clinical processed_data/clinical/LGG_clinicalMatrix --mimir_dir "$R/mimir_fixed/lgg" \
        --tasks Grade --gpu "$GPU" --runs "${runs[@]}" --out_dir "$EXT/final_down_grade_lgg" ;;
    *) echo "모르는 단계: $s" >&2; exit 1 ;;
  esac
done
echo "$(date) STAGE G DONE ($*)"
