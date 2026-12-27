#!/usr/bin/env bash
# Xena 허브에서 원자료를 한 번에 파일 하나씩, 간격을 두고 받는다.
# 허브가 요청 과다(429)로 막으면 재시도를 몰아 보내지 않고 길게 쉰다.
#
#   scripts/fetch_xena_slow.sh LGG BLCA HNSC ...
#   FIRST_WAIT=3600  첫 요청 전 대기(초)      GAP=300  성공 뒤 다음 파일까지 대기(초)
#
# 받는 자리는 fetch_xena_cohort.sh 와 같다. 그 스크립트는 파일이 있으면 건너뛰므로,
# 여기서 다 받은 뒤 fetch_xena_cohort.sh <암종> 을 돌리면 전처리만 한다.
# 진행 상황: results/ext/logs/xena_download.log, 암종별 완료 표시: raw_data/.done_<암종>
set -uo pipefail
CODE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$CODE/.." && pwd)"
RAW="$ROOT/raw_data"
CLIN="$CODE/processed_data/clinical"
SURVEY="$RAW/survey"                       # 단계 B 집계 때 받아 둔 작은 파일
LOG="$CODE/results/ext/logs/xena_download.log"
UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
FIRST_WAIT="${FIRST_WAIT:-3600}"
GAP="${GAP:-300}"
mkdir -p "$RAW" "$CLIN" "$(dirname "$LOG")"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

ok_file() {   # 받은 파일이 온전한가
  local f=$1
  [[ -s "$f" ]] || return 1
  if [[ "$f" == *.gz ]]; then gzip -t "$f" 2>/dev/null; else head -c 200 "$f" | grep -q "sampleID"; fi
}

get() {       # get <url> <dest> [미리 받아 둔 사본]
  local url=$1 dest=$2 cached=${3:-} blocked=0 other=0 code rc
  if ok_file "$dest"; then say "있음 $dest"; return 0; fi
  if [[ -n "$cached" ]] && ok_file "$cached"; then cp "$cached" "$dest"; say "사본 사용 $dest"; return 0; fi
  while :; do
    code=$(curl -sfL -A "$UA" -C - -o "$dest.part" -w '%{http_code}' "$url"); rc=$?
    if [[ $rc -eq 0 || "$code" == "416" ]] && ok_file "$dest.part"; then
      mv "$dest.part" "$dest"; say "받음 $dest ($(du -h "$dest" | cut -f1))"
      sleep "$GAP"; return 0
    fi
    if [[ "$code" == "429" ]]; then
      blocked=$((blocked + 1))
      local w=$(( blocked >= 3 ? 10800 : blocked * 3600 ))
      say "429 차단 ($blocked 번째) — ${w}초 쉼: $url"
      sleep "$w"; continue
    fi
    other=$((other + 1))
    say "실패 http=$code curl=$rc ($other 번째): $url"
    if [[ "$code" == "404" || $other -ge 5 ]]; then say "포기 $dest"; return 1; fi
    [[ $rc -eq 0 ]] && rm -f "$dest.part"     # 받았는데 깨진 파일이면 처음부터
    sleep 1800
  done
}

say "시작: $* (첫 요청까지 ${FIRST_WAIT}초 대기, 파일 사이 ${GAP}초)"
sleep "$FIRST_WAIT"
for COH in "$@"; do
  bad=0
  get "https://gdc.xenahubs.net/download/TCGA-${COH}.star_tpm.tsv.gz" "$RAW/TCGA-${COH}.star_tpm.tsv.gz" || bad=1
  get "https://gdc.xenahubs.net/download/TCGA-${COH}.methylation450.tsv.gz" "$RAW/TCGA-${COH}.methylation450.tsv.gz" || bad=1
  get "https://gdc.xenahubs.net/download/TCGA-${COH}.protein.tsv.gz" "$RAW/TCGA-${COH}.protein.tsv.gz" || bad=1
  get "https://gdc.xenahubs.net/download/TCGA-${COH}.survival.tsv.gz" "$CLIN/TCGA-${COH}.survival.tsv.gz" \
      "$SURVEY/TCGA-${COH}.survival.tsv.gz" || bad=1
  get "https://tcga.xenahubs.net/download/TCGA.${COH}.sampleMap/${COH}_clinicalMatrix" "$CLIN/${COH}_clinicalMatrix" \
      "$SURVEY/${COH}_clinicalMatrix" || bad=1
  if [[ $bad -eq 0 ]]; then touch "$RAW/.done_${COH}"; say "완료 ${COH}"; else touch "$RAW/.failed_${COH}"; say "일부 실패 ${COH}"; fi
done
say "끝"
