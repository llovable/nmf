#!/usr/bin/env bash
# 확장 암종(BLCA, HNSC, STAD, THCA)에 아직 없는 원자료 17개를 한 번에 하나씩 차례로 받는다.
# 다른 스크립트에 기대지 않으므로 이 파일만 복사해 PC(맥/리눅스/WSL/Git Bash)에서도 돌릴 수 있다.
#
#   bash fetch_urls_seq.sh [오믹스 폴더] [임상 폴더]
#     기본값: ./raw_data  ./clinical
#     서버:   bash fetch_urls_seq.sh /home/dyan/nmf/raw_data /home/dyan/nmf/mochi_code/processed_data/clinical
#   GAP=120          성공 뒤 다음 파일까지 쉬는 시간(초)
#   BLOCK_WAIT=3600  요청 과다(429)로 막혔을 때 쉬는 시간(초)
#
# 이미 온전히 받은 파일은 건너뛰고, 받다 끊긴 파일(.part)은 이어 받는다.
# 중간에 꺼도 다시 실행하면 남은 것부터 계속한다.
set -uo pipefail

GDC="https://gdc.xenahubs.net/download"
LEGACY="https://tcga.xenahubs.net/download"

# "폴더종류 주소". raw = 오믹스 폴더, clin = 임상 폴더. 작은 파일을 먼저 받는다.
ITEMS=(
  "clin $GDC/TCGA-HNSC.survival.tsv.gz"
  "clin $GDC/TCGA-STAD.survival.tsv.gz"
  "clin $GDC/TCGA-THCA.survival.tsv.gz"
  "clin $LEGACY/TCGA.HNSC.sampleMap/HNSC_clinicalMatrix"
  "clin $LEGACY/TCGA.STAD.sampleMap/STAD_clinicalMatrix"
  "clin $LEGACY/TCGA.THCA.sampleMap/THCA_clinicalMatrix"

  "raw $GDC/TCGA-HNSC.protein.tsv.gz"
  "raw $GDC/TCGA-STAD.protein.tsv.gz"
  "raw $GDC/TCGA-THCA.protein.tsv.gz"

  "raw $GDC/TCGA-BLCA.star_tpm.tsv.gz"
  "raw $GDC/TCGA-HNSC.star_tpm.tsv.gz"
  "raw $GDC/TCGA-STAD.star_tpm.tsv.gz"
  "raw $GDC/TCGA-THCA.star_tpm.tsv.gz"

  "raw $GDC/TCGA-BLCA.methylation450.tsv.gz"
  "raw $GDC/TCGA-HNSC.methylation450.tsv.gz"
  "raw $GDC/TCGA-STAD.methylation450.tsv.gz"
  "raw $GDC/TCGA-THCA.methylation450.tsv.gz"
)

RAW="${1:-./raw_data}"
CLIN="${2:-./clinical}"
GAP="${GAP:-120}"
BLOCK_WAIT="${BLOCK_WAIT:-3600}"
MAX_FAIL=5                                  # 429 가 아닌 실패를 파일당 몇 번까지 다시 해 볼지
UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
mkdir -p "$RAW" "$CLIN"
LOG="$RAW/fetch_urls_seq.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

ok_file() {   # 받은 파일이 온전한가. gz 는 압축 검사, 임상 행렬은 첫 줄의 sampleID 로 본다.
  local f=$1 name=${2:-$1}
  [[ -s "$f" ]] || return 1
  if [[ "$name" == *.gz ]]; then gzip -t "$f" 2>/dev/null; else head -c 200 "$f" | grep -q "sampleID"; fi
}

get() {       # get <주소> <저장 경로>
  local url=$1 dest=$2 fail=0 code rc
  while :; do
    # -C - : .part 가 있으면 이어 받는다. -f : 오류 응답 본문을 파일에 쓰지 않는다.
    code=$(curl -sfL -A "$UA" -C - -o "$dest.part" -w '%{http_code}' "$url"); rc=$?
    # 416 은 .part 가 이미 끝까지 받아진 경우다.
    if [[ $rc -eq 0 || "$code" == "416" ]] && ok_file "$dest.part" "$dest"; then
      mv "$dest.part" "$dest"
      say "받음   $dest ($(du -h "$dest" | cut -f1))"
      return 0
    fi
    if [[ "$code" == "429" ]]; then
      say "429 차단 — ${BLOCK_WAIT}초 쉼: $url"
      sleep "$BLOCK_WAIT"; continue
    fi
    fail=$((fail + 1))
    say "실패 http=$code curl=$rc ($fail/$MAX_FAIL): $url"
    if [[ "$code" == "404" || $fail -ge $MAX_FAIL ]]; then say "포기   $dest"; return 1; fi
    [[ $rc -eq 0 ]] && rm -f "$dest.part"   # 끝까지 받았는데 깨진 파일이면 처음부터
    sleep 60
  done
}

n=${#ITEMS[@]}
say "시작: 파일 ${n}개 (오믹스 → $RAW, 임상 → $CLIN, 파일 사이 ${GAP}초)"
bad=()
for i in "${!ITEMS[@]}"; do
  read -r kind url <<< "${ITEMS[$i]}"
  name=${url##*/}
  if [[ "$kind" == clin ]]; then dest="$CLIN/$name"; else dest="$RAW/$name"; fi
  if ok_file "$dest"; then say "[$((i + 1))/$n] 있음   $dest"; continue; fi
  say "[$((i + 1))/$n] $name"
  get "$url" "$dest" || bad+=("$name")
  [[ $i -lt $((n - 1)) ]] && sleep "$GAP"
done

if [[ ${#bad[@]} -eq 0 ]]; then
  say "끝: 모두 받음"
else
  say "끝: 못 받은 파일 ${#bad[@]}개 — ${bad[*]}"
  exit 1
fi
