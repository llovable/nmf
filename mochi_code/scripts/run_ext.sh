#!/usr/bin/env bash
# 확장 실험(단계 C): 기존 절차를 그대로, 출력만 results/ext/ 로 보낸다.
# 기존 스크립트를 환경변수로 불러 쓸 뿐 설정은 하나도 바꾸지 않는다.
#
#   COHORTS="lgg hnsc" SEEDS="0 1 2" GPU=0 scripts/run_ext.sh [단계...]
#   단계: fetch mimir stage5c c3 ablate nsweep eval   (기본: fetch 뺀 전부, 이 순서)
#   EXT=results/ext/smoke 처럼 주면 출력 뿌리를 바꾼다 (시범 실행용).
#
# 단계별 소요 시간은 $EXT/logs/timing.tsv 에 쌓인다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
EXT="${EXT:-results/ext}"
export COHORTS="${COHORTS:?COHORTS 를 주세요 (예: \"lgg hnsc\")}"
export SEEDS="${SEEDS:-0 1 2}"
export GPU="${GPU:-0}"
export PY="${PY:-python}"
VENV="${MOCHI_VENV:-$ROOT/../.nmf/bin/activate}"
# shellcheck disable=SC1091
[[ -f "$VENV" ]] && source "$VENV"
mkdir -p "$EXT/logs"
STEPS=("$@"); [[ ${#STEPS[@]} -eq 0 ]] && STEPS=(mimir stage5c c3 ablate nsweep eval)

# 출력 뿌리. 기존 스크립트의 기본값(results/current/...)을 덮는다.
export R="$EXT"
export RES_5C="$ROOT/$EXT/lr_stage5c"
export CTL_ROOT="$EXT/lr_ctl"
export MIMIR_ROOT="$EXT/mimir_fixed"

tag="$(echo "$COHORTS" | tr ' ' '-')_s$(echo "$SEEDS" | tr -d ' ')"
step() {
  local name=$1; shift
  local log="$EXT/logs/${name}_${tag}.log" t0=$SECONDS
  echo "$(date) >>> $name ($COHORTS / seeds $SEEDS / GPU $GPU)"
  "$@" > "$log" 2>&1 || { echo "$(date) !!! $name 실패 — $log"; printf '%s\t%s\t%s\t%s\tFAIL\n' "$name" "$COHORTS" "$SEEDS" "$((SECONDS - t0))" >> "$EXT/logs/timing.tsv"; exit 1; }
  printf '%s\t%s\t%s\t%s\tok\n' "$name" "$COHORTS" "$SEEDS" "$((SECONDS - t0))" >> "$EXT/logs/timing.tsv"
  echo "$(date) <<< $name $((SECONDS - t0))s"
}

for s in "${STEPS[@]}"; do
  case "$s" in
    fetch)   for c in $COHORTS; do step "fetch_$c" bash scripts/fetch_xena_cohort.sh "$(echo "$c" | tr 'a-z' 'A-Z')"; done ;;
    mimir)   step mimir   bash scripts/train_baselines.sh ;;          # brca 가 아니면 MIMIR 만 학습한다
    stage5c) step stage5c env RES="$RES_5C" bash scripts/train_stage5c.sh ;;
    c3)      step c3      env RES="$RES_5C" bash scripts/train_c3.sh ;;
    ablate)  step ablate  bash scripts/train_ablate_p0.sh ;;
    nsweep)  step nsweep  env RES="$ROOT/$EXT/lr_nsweep" bash scripts/train_nsweep.sh ;;
    eval)    for st in bench c3 val ctl nsweep cell_rate clinical; do step "eval_$st" bash scripts/eval_final.sh "$st"; done ;;
    *) echo "모르는 단계: $s" >&2; exit 1 ;;
  esac
done
echo "$(date) EXT DONE ($COHORTS)"
