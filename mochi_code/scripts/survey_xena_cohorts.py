#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""단계 B: Xena GDC 허브의 TCGA 전 암종에서 세 분석 교집합 표본 수를 센다 (학습 없음).

RNA(star_tpm)와 메틸화(methylation450)는 gzip 스트림의 첫 줄(표본 ID)만 읽고 끊는다.
RPPA(protein), 생존표, 임상 행렬은 작아서 통째로 받는다.
표본 규칙은 prepare_gate_data.py 와 같다: 원발 종양(01), 15자리 바코드, 세 분석 교집합,
정렬 후 default_rng(42) 순열로 70/15/15.

출력: results/ext/cohort_survey/cohort_survey.tsv, headers/<COH>.<분석>.ids.txt
"""

import gzip
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from prepare_gate_data import is_tumor_01, norm15, pick_columns, split_ids  # noqa: E402

RAW = HERE.parent / "raw_data"
CACHE = RAW / "survey"
OUT = HERE / "results" / "ext" / "cohort_survey"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
GDC = "https://gdc.xenahubs.net/download"
LEGACY = "https://tcga.xenahubs.net/download"

COHORTS = ("ACC BLCA BRCA CESC CHOL COAD DLBC ESCA GBM HNSC KICH KIRC KIRP LAML LGG LIHC LUAD "
           "LUSC MESO OV PAAD PCPG PRAD READ SARC SKCM STAD TGCT THCA THYM UCEC UCS UVM").split()
EXPECT = {"BRCA": 631, "LUAD": 319, "KIRC": 291}


def header_ids(url, dest):
    """gzip 첫 줄만 읽는다. 받은 ID 목록은 dest 에 한 줄씩 저장해 다시 쓴다."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest.read_text().split("\n")
    cmd = f"curl -sfL -A '{UA}' '{url}' | gzip -dc 2>/dev/null | head -n 1"
    ids = []
    for attempt in range(6):
        time.sleep(3 if attempt == 0 else 30 * attempt)
        line = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout
        ids = line.rstrip("\n").split("\t")[1:]
        if ids:
            break
        code = subprocess.run(["curl", "-sIL", "-A", UA, "-o", "/dev/null", "-w", "%{http_code}", url],
                              capture_output=True, text=True).stdout.strip()
        print(f"  [재시도 {attempt + 1}] {url} http={code}", flush=True)
        if code == "404":
            break
    if not ids:
        return None
    dest.write_text("\n".join(ids))
    return ids


def fetch(url, dest):
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    for attempt in range(5):
        time.sleep(2 if attempt == 0 else 30 * attempt)
        r = subprocess.run(["curl", "-sfL", "-A", UA, "-o", str(dest) + ".part", url])
        if r.returncode == 0:
            break
        print(f"  [재시도 {attempt + 1}] {url} curl={r.returncode}", flush=True)
    if r.returncode != 0:
        Path(str(dest) + ".part").unlink(missing_ok=True)
        return False
    Path(str(dest) + ".part").rename(dest)
    return True


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    (OUT / "headers").mkdir(parents=True, exist_ok=True)
    rows = []
    for coh in COHORTS:
        rec = {"cohort": coh}
        ids = {}
        for key, suffix in (("rna", "star_tpm"), ("methyl", "methylation450"), ("protein", "protein")):
            got = header_ids(f"{GDC}/TCGA-{coh}.{suffix}.tsv.gz", OUT / "headers" / f"{coh}.{key}.ids.txt")
            ids[key] = got
            rec[f"n01_{key}"] = (len({norm15(s) for s in got if is_tumor_01(s)}) if got else np.nan)
        if any(v is None for v in ids.values()):
            rec["note"] = "파일 없음: " + ",".join(k for k, v in ids.items() if v is None)
            rows.append(rec)
            print(rec, flush=True)
            continue
        sets = {k: {norm15(s) for s in v if is_tumor_01(s)} for k, v in ids.items()}
        common = sorted(sets["rna"] & sets["methyl"] & sets["protein"])
        maps = {k: pick_columns(v, set(common)) for k, v in ids.items()}
        common = [c for c in common if all(c in m for m in maps.values())]
        n = len(common)
        rec["n_triple"] = n
        if n:
            tr, va, te = split_ids(common, seed=42)
            rec.update(n_train=len(tr), n_val=len(va), n_test=len(te))
        if coh in EXPECT:
            rec["expected"] = EXPECT[coh]
            rec["match"] = (n == EXPECT[coh])

        # RPPA: 항체 수와 교집합 표본에서의 원래 결측률
        pf = RAW / f"TCGA-{coh}.protein.tsv.gz"
        if n and fetch(f"{GDC}/TCGA-{coh}.protein.tsv.gz", pf):
            prot = pd.read_csv(pf, sep="\t", index_col=0)
            sub = prot[[maps["protein"][c] for c in common]]
            rec["rppa_antibodies"] = prot.shape[0]
            rec["rppa_na_rate"] = float(sub.isna().mean().mean())
            rec["rppa_all_na_rows"] = int(sub.isna().all(axis=1).sum())

        # 전체 생존 (eval_survival.load_survival 과 같은 조건: OS, OS.time > 0)
        sf = CACHE / f"TCGA-{coh}.survival.tsv.gz"
        if n and fetch(f"{GDC}/TCGA-{coh}.survival.tsv.gz", sf):
            sv = pd.read_csv(sf, sep="\t")
            sv["s15"] = sv["sample"].map(norm15)
            sv["_t"] = sv["sample"].astype(str).str[13:15].eq("01")
            sv = sv.sort_values(["_t", "sample"], ascending=[False, True]).drop_duplicates("s15").set_index("s15")
            sv = sv.reindex(common)
            ok = sv["OS"].notna() & sv["OS.time"].notna() & (pd.to_numeric(sv["OS.time"], errors="coerce") > 0)
            rec["os_usable"] = int(ok.sum())
            rec["os_events"] = int((sv.loc[ok, "OS"] == 1).sum())
            te_ok = ok.reindex(te)
            rec["os_events_test"] = int((sv.loc[te, "OS"][te_ok] == 1).sum())

        # 병기 (eval_downstream 과 같은 열: pathologic_stage, III+ 대 I/II)
        cf = CACHE / f"{coh}_clinicalMatrix"
        if n and fetch(f"{LEGACY}/TCGA.{coh}.sampleMap/{coh}_clinicalMatrix", cf):
            cl = pd.read_csv(cf, sep="\t", index_col=0, low_memory=False)
            cl.index = cl.index.map(norm15)
            cl = cl[~cl.index.duplicated()].reindex(common)
            if "pathologic_stage" in cl.columns:
                st = cl["pathologic_stage"].astype(str)
                known = st.str.startswith("Stage ")
                late = st.str.startswith(("Stage III", "Stage IV"))
                rec["stage_known"] = int(known.sum())
                rec["stage_late"] = int((late & known).sum())
                rec["stage_late_test"] = int((late & known).reindex(te).sum())
            else:
                rec["stage_known"] = 0
            rec["other_stage_cols"] = ",".join(c for c in cl.columns if "stage" in c.lower()
                                               and c != "pathologic_stage" and cl[c].notna().sum() > 0)
        rows.append(rec)
        print(rec, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cohort_survey.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"saved {OUT / 'cohort_survey.tsv'}")


if __name__ == "__main__":
    main()
