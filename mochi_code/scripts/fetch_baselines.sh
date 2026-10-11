#!/usr/bin/env bash
# 비교군 공식 구현을 저장소 루트의 baselines/ 에 받는다 (gitignore). 코드는 수정하지 않는다.
# 최종 표를 만들 때 쓴 커밋에 고정한다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
B="$ROOT/baselines"
mkdir -p "$B"

clone_at() {
  local url="$1" dir="$2" sha="$3"
  if [[ -d "$dir/.git" ]]; then
    echo "skip $dir"
  else
    git clone "$url" "$dir"
  fi
  git -C "$dir" checkout -q "$sha"
  echo "$dir @ $(git -C "$dir" rev-parse --short HEAD)"
}

clone_at https://github.com/Noble-Lab/MIMIR.git          "$B/MIMIR"    af81f1b36cb9eb00053b248d7c71d86f7c29c965
clone_at https://github.com/compbiolabucf/OmicsNMF.git   "$B/OmicsNMF" 1eb4cd8eea84670562abae4021a7f9999fb86bff
clone_at https://github.com/zhangxiaoyu11/OmiTrans.git   "$B/OmiTrans" 8240a4ebad5c549595574c6e0ec7c2774073168b
echo "baselines ready at $B"
