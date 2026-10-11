#!/usr/bin/env bash
# TCGA 코호트 원자료를 Xena 에서 받아 전처리한다. 이미 있으면 건너뛴다.
# 사용: fetch_xena_cohort.sh BRCA|LUAD|KIRC
#
# 받는 것
#   raw_data/TCGA-<COH>.{star_tpm,protein,methylation450}.tsv.gz   (저장소 루트, gitignore)
#   mochi_code/processed_data/clinical/<COH>_clinicalMatrix, TCGA-<COH>.survival.tsv.gz
#   공통 주석 (한 번만): hallmark.gmt, gencode.probeMap, methyl450.probeMap
# 만드는 것
#   mochi_code/processed_data/gate_<coh>/{rna,protein,methy}.{train,val,test}.tsv
#   (prepare_gate_data.py: 원발 종양, 세 오믹스 교집합, 70/15/15 분할 시드 42,
#    분산 상위 유전자 2000·CpG 5000 은 train 에서만 고른다)
set -euo pipefail
COHORT="${1:?usage: $0 BRCA|LUAD|KIRC}"
coh="$(echo "$COHORT" | tr 'A-Z' 'a-z')"
CODE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$CODE/.." && pwd)"
RAW="${RAW:-$ROOT/raw_data}"
CLIN="${CLIN:-$CODE/processed_data/clinical}"
OUT="${OUT:-$CODE/processed_data/gate_$coh}"
PY="${PY:-python3}"
UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
mkdir -p "$RAW" "$CLIN"

fetch() {
  local url="$1" dest="$2"
  if [[ -f "$dest" && -s "$dest" ]]; then
    echo "skip $dest"
    return
  fi
  echo "GET $url"
  curl -fL --retry 5 --retry-delay 8 -A "$UA" -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
  echo "saved $dest ($(du -h "$dest" | cut -f1))"
}

fetch "https://gdc.xenahubs.net/download/TCGA-${COHORT}.star_tpm.tsv.gz" \
  "$RAW/TCGA-${COHORT}.star_tpm.tsv.gz"
fetch "https://gdc.xenahubs.net/download/TCGA-${COHORT}.protein.tsv.gz" \
  "$RAW/TCGA-${COHORT}.protein.tsv.gz"
fetch "https://gdc.xenahubs.net/download/TCGA-${COHORT}.methylation450.tsv.gz" \
  "$RAW/TCGA-${COHORT}.methylation450.tsv.gz"
fetch "https://tcga.xenahubs.net/download/TCGA.${COHORT}.sampleMap/${COHORT}_clinicalMatrix" \
  "$CLIN/${COHORT}_clinicalMatrix"
# 생존 평가(eval_survival.py)에 필요하다. 임상 행렬과 다른 파일이다.
fetch "https://gdc.xenahubs.net/download/TCGA-${COHORT}.survival.tsv.gz" \
  "$CLIN/TCGA-${COHORT}.survival.tsv.gz"

# 코호트 공통 주석. 생물학 보존 평가(eval_biology / eval_amplitude)가 쓴다.
fetch "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2023.2.Hs/h.all.v2023.2.Hs.symbols.gmt" \
  "$CLIN/hallmark.gmt"
fetch "https://gdc.xenahubs.net/download/illuminaMethyl450_hg38_GDC" \
  "$CLIN/methyl450.probeMap"
fetch "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_22/gencode.v22.metadata.HGNC.gz" \
  "$RAW/gencode.v22.metadata.HGNC.gz"

"$PY" - "$RAW" "$CLIN" <<'PY'
import gzip, sys
from pathlib import Path
raw, clin = Path(sys.argv[1]), Path(sys.argv[2])
src = raw / "gencode.v22.metadata.HGNC.gz"
dst = clin / "gencode.probeMap"
if src.exists() and not dst.exists():
    rows = ["id\tgene"]
    with gzip.open(src, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0].startswith("ENSG"):
                rows.append(f"{p[0]}\t{p[1]}")
    dst.write_text("\n".join(rows) + "\n")
    print(f"wrote {dst} n={len(rows)-1}")
else:
    print("gencode.probeMap", "exists" if dst.exists() else "skip")
PY

echo "${COHORT} downloads ready at $RAW"
if [[ -f "$OUT/rna.train.tsv" ]]; then
  echo "skip preprocess ($OUT already has rna.train.tsv)"
else
  echo "preprocessing into $OUT"
  "$PY" "$CODE/prepare_gate_data.py" \
    --rna "$RAW/TCGA-${COHORT}.star_tpm.tsv.gz" \
    --methy "$RAW/TCGA-${COHORT}.methylation450.tsv.gz" \
    --protein "$RAW/TCGA-${COHORT}.protein.tsv.gz" \
    --out_dir "$OUT"
fi
echo "done ${COHORT}"
