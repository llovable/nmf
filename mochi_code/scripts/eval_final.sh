#!/usr/bin/env bash
# 최종 표를 만든 평가. 체크포인트만 읽는다 (학습 없음).
#
#   scripts/eval_final.sh bench      표 1–3, S1, S2 : 검사 집합 벤치마크          → results/current/final_bench_<coh>/
#   scripts/eval_final.sh c3         표 1–3 의 "+NMF 잔차" 열                       → final_c3_<coh>/
#   scripts/eval_final.sh val        표 S7 : 잔차의 검증 집합 확인 (c2·c3·MIMIR)    → final_val_<coh>/
#   scripts/eval_final.sh ctl        표 5, S3 : 7-arm 제거실험                      → final_ctl_<coh>/
#   scripts/eval_final.sh nsweep     표 6 : 학습 환자 수 곡선                       → final_nsweep_<coh>/
#   scripts/eval_final.sh cell_rate  표 4 : 칸 사다리 c0/c1/c2 × 결측률 (짝지음)    → lr_stage5c/cell_rate.tsv
#   scripts/eval_final.sh clinical   표 7–9, S4(일부), S5 : 하위과제·생존·생물학     → final_{down,surv,bio,amp}_<coh>/
#   scripts/eval_final.sh lod        확장: 검출 한계형 MNAR, 모든 방법 (all 에는 없음)  → results/ext/final_lod_<coh>/
#   scripts/eval_final.sh all        위 전부 순서대로
#
# 입력 체크포인트 (results/current/ 기준)
#   lr_stage5c/c{0,1,2,3}/<coh>_s{0,1,2}/nmf_tf_best.ckpt   train_stage5c.sh, train_c3.sh
#   lr_ctl/<arm>/<coh>_s{0,1,2}/nmf_tf_best.ckpt            train_ablate_p0.sh
#   lr_nsweep/{n100,n200,n300,full}/<coh>_s{0,1,2}/         train_nsweep.sh
#   mimir_fixed/<coh>/shared_best.pt                        train_baselines.sh
#   official/{omicsnmf,omitrans}/*.ckpt (BRCA)              train_baselines.sh
set -euo pipefail
STAGE="${1:?usage: $0 bench|c3|val|ctl|nsweep|cell_rate|clinical|lod|all}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
GPU="${GPU:-0}"
COHORTS="${COHORTS:-brca luad kirc}"
SEEDS="${SEEDS:-0 1 2}"
cd "$ROOT"
VENV="${MOCHI_VENV:-$ROOT/../.nmf/bin/activate}"
# shellcheck disable=SC1091
[[ -f "$VENV" ]] && source "$VENV"
# BLAS 스레드를 묶지 않으면 softImpute 의 SVD 가 코어를 전부 잡고 수십 배 느려진다.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
R="${R:-results/current}"     # 확장 실험은 R=results/ext 로 준다 (입력 체크포인트와 출력 모두)
CL=processed_data/clinical

ck() { echo "$R/lr_stage5c/$1/${2}_s$3/nmf_tf_best.ckpt"; }

stage_bench() {
  for coh in $COHORTS; do
    runs=()
    for s in $SEEDS; do
      runs+=("MOCHI=$(ck c2 "$coh" "$s")" "MOCHI-noTok=$(ck c1 "$coh" "$s")" "MOCHI-meanCell=$(ck c0 "$coh" "$s")"
             "MOCHI-noNMF=$R/lr_ctl/none/${coh}_s$s/nmf_tf_best.ckpt"
             "MOCHI-ctlBase=$R/lr_ctl/ctl_base/${coh}_s$s/nmf_tf_best.ckpt")
    done
    off=(); [[ "$coh" == brca ]] && off=(--official_dir "$R/official")
    echo "$(date) === bench $coh ==="
    "$PY" -u eval_final_bench.py --data_dir "processed_data/gate_$coh" --split test \
      --runs "${runs[@]}" --mimir_dir "$R/mimir_fixed/$coh" "${off[@]}" --gpu "$GPU" \
      --out_dir "$R/final_bench_$coh"
  done
}

stage_c3() {
  for coh in $COHORTS; do
    runs=(); for s in $SEEDS; do runs+=("MOCHI-resid=$(ck c3 "$coh" "$s")"); done
    echo "$(date) === c3 $coh ==="
    "$PY" -u eval_final_bench.py --data_dir "processed_data/gate_$coh" --split test \
      --runs "${runs[@]}" --skip_slow --gpu "$GPU" --out_dir "$R/final_c3_$coh"
  done
}

stage_val() {
  for coh in $COHORTS; do
    runs=(); for s in $SEEDS; do runs+=("MOCHI=$(ck c2 "$coh" "$s")" "MOCHI-resid=$(ck c3 "$coh" "$s")"); done
    echo "$(date) === val $coh ==="
    "$PY" -u eval_final_bench.py --data_dir "processed_data/gate_$coh" --split val \
      --runs "${runs[@]}" --mimir_dir "$R/mimir_fixed/$coh" --skip_slow --gpu "$GPU" \
      --out_dir "$R/final_val_$coh"
  done
}

stage_ctl() {
  for coh in $COHORTS; do
    runs=()
    for arm in ctl_base w0 nmf0 lw0_nmf0 none resid resid_nmf0; do
      for s in $SEEDS; do
        f="$R/lr_ctl/$arm/${coh}_s$s/nmf_tf_best.ckpt"; [[ -f "$f" ]] && runs+=("$arm=$f")
      done
    done
    echo "$(date) === ctl $coh ==="
    "$PY" -u eval_final_bench.py --data_dir "processed_data/gate_$coh" --split test \
      --runs "${runs[@]}" --skip_slow --rates 0.3 --mask_seeds 0 1 2 --gpu "$GPU" \
      --out_dir "$R/final_ctl_$coh"
  done
}

stage_nsweep() {
  for coh in $COHORTS; do
    runs=()
    for n in n100 n200 n300 full; do
      for s in $SEEDS; do
        f="$R/lr_nsweep/$n/${coh}_s$s/nmf_tf_best.ckpt"; [[ -f "$f" ]] && runs+=("$n=$f")
      done
    done
    echo "$(date) === nsweep $coh ==="
    "$PY" -u eval_final_bench.py --data_dir "processed_data/gate_$coh" --split test \
      --runs "${runs[@]}" --skip_slow --rates 0.3 --mask_seeds 0 --gpu "$GPU" \
      --out_dir "$R/final_nsweep_$coh"
  done
}

stage_cell_rate() {
  echo "$(date) === cell_rate ==="
  # shellcheck disable=SC2086
  "$PY" -u eval_cell_rate.py --root "$R/lr_stage5c" --cohorts $COHORTS --stages c0 c1 c2 \
    --seeds $SEEDS --rates 0.1 0.3 0.5 0.7 0.9 --split test --gpu "$GPU" \
    --out "$R/lr_stage5c/cell_rate.tsv"
}

stage_clinical() {
  for coh in $COHORTS; do
    U="$(echo "$coh" | tr 'a-z' 'A-Z')"
    runs=()
    for s in $SEEDS; do
      runs+=("MOCHI-s$s=$(ck c2 "$coh" "$s")" "MOCHI-noTok-s$s=$(ck c1 "$coh" "$s")"
             "MOCHI-noNMF-s$s=$R/lr_ctl/none/${coh}_s$s/nmf_tf_best.ckpt"
             "MOCHI-resid-s$s=$(ck c3 "$coh" "$s")")
    done
    off=none; [[ "$coh" == brca ]] && off="$R/official"
    echo "$(date) === downstream $coh ==="
    "$PY" -u eval_downstream.py --data_dir "processed_data/gate_$coh" --clinical "$CL/${U}_clinicalMatrix" \
      --mimir_dir "$R/mimir_fixed/$coh" --gpu "$GPU" --runs "${runs[@]}" --out_dir "$R/final_down_$coh"
    echo "$(date) === survival $coh ==="
    "$PY" -u eval_survival.py --data_dir "processed_data/gate_$coh" --surv "$CL/TCGA-$U.survival.tsv.gz" \
      --mimir_dir "$R/mimir_fixed/$coh" --gpu "$GPU" --runs "${runs[@]}" --official_dir "$off" \
      --out_dir "$R/final_surv_$coh"
    echo "$(date) === biology $coh ==="
    "$PY" -u eval_biology.py --data_dir "processed_data/gate_$coh" --clinical "$CL/${U}_clinicalMatrix" \
      --mimir_dir "$R/mimir_fixed/$coh" --gpu "$GPU" --runs "${runs[@]}" --out_dir "$R/final_bio_$coh"
    echo "$(date) === amplitude $coh ==="
    "$PY" -u eval_amplitude.py --data_dir "processed_data/gate_$coh" --clinical "$CL/${U}_clinicalMatrix" \
      --mimir_dir "$R/mimir_fixed/$coh" --gpu "$GPU" --runs "${runs[@]}" --out_dir "$R/final_amp_$coh"
  done
}

# 검출 한계형 MNAR (확장 실험 단계 D). 체크포인트는 $R 에서 읽고 결과는 $LOD_OUT 에 쓴다.
# 규칙이 결정적이어서 마스크 시드는 하나만 돈다. 모든 방법(잔차 포함)을 한 번에 잰다.
stage_lod() {
  LOD_OUT="${LOD_OUT:-results/ext}"
  for coh in $COHORTS; do
    runs=()
    for s in $SEEDS; do
      runs+=("MOCHI=$(ck c2 "$coh" "$s")" "MOCHI-noTok=$(ck c1 "$coh" "$s")" "MOCHI-meanCell=$(ck c0 "$coh" "$s")"
             "MOCHI-noNMF=$R/lr_ctl/none/${coh}_s$s/nmf_tf_best.ckpt"
             "MOCHI-ctlBase=$R/lr_ctl/ctl_base/${coh}_s$s/nmf_tf_best.ckpt"
             "MOCHI-resid=$(ck c3 "$coh" "$s")")
    done
    off=(); [[ "$coh" == brca ]] && off=(--official_dir "$R/official")
    echo "$(date) === lod $coh ==="
    "$PY" -u eval_final_bench.py --data_dir "processed_data/gate_$coh" --split test \
      --runs "${runs[@]}" --mimir_dir "$R/mimir_fixed/$coh" "${off[@]}" --gpu "$GPU" \
      --mechanisms lod --mask_seeds 0 --out_dir "$LOD_OUT/final_lod_$coh"
  done
}

case "$STAGE" in
  bench|c3|val|ctl|nsweep|cell_rate|clinical|lod) "stage_$STAGE" ;;
  all) for st in bench c3 val ctl nsweep cell_rate clinical; do "stage_$st"; done ;;
  *) echo "unknown stage: $STAGE" >&2; exit 1 ;;
esac
echo "$(date) EVAL $STAGE DONE"
