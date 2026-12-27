#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""단계 B 보조: NCI GDC API 로 TCGA 암종별 세 분석 교집합 표본 수를 센다.

Xena 허브가 요청 제한(429)으로 막혀 있을 때의 대체 집계다. Xena GDC 허브는 GDC 자료에서
만들어지므로 수가 같을 것으로 기대하지만 같다는 보장은 없다. 그래서 Xena 에서 이미 센
암종과 나란히 비교해 일치 여부를 함께 적는다. 최종 표본 수는 Xena 행렬 기준이다.

표본 규칙: Primary Tumor(01), 15자리 바코드, RNA(STAR - Counts) ∩ 450K 메틸화 ∩ RPPA.
출력: results/ext/cohort_survey/cohort_survey_gdc.tsv
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "results" / "ext" / "cohort_survey"
API = "https://api.gdc.cancer.gov"
COHORTS = ("ACC BLCA BRCA CESC CHOL COAD DLBC ESCA GBM HNSC KICH KIRC KIRP LAML LGG LIHC LUAD "
           "LUSC MESO OV PAAD PCPG PRAD READ SARC SKCM STAD TGCT THCA THYM UCEC UCS UVM").split()

KINDS = {
    "rna": [("data_type", "Gene Expression Quantification"), ("analysis.workflow_type", "STAR - Counts")],
    "methyl": [("data_type", "Methylation Beta Value"), ("platform", "Illumina Human Methylation 450")],
    "protein": [("data_type", "Protein Expression Quantification")],
}


def post(endpoint, payload):
    req = urllib.request.Request(f"{API}/{endpoint}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.load(r)
    time.sleep(1.0)
    return out["data"]


def flt(pairs):
    return {"op": "and", "content": [{"op": "in", "content": {"field": f, "value": [v]}} for f, v in pairs]}


def sample_set(coh, kind):
    data = post("files", {
        "filters": flt([("cases.project.project_id", f"TCGA-{coh}"), ("access", "open")] + KINDS[kind]),
        "fields": "cases.samples.submitter_id,cases.samples.sample_type",
        "size": 20000, "format": "JSON"})
    assert data["pagination"]["total"] <= 20000
    ids = set()
    for h in data["hits"]:
        for c in h.get("cases", []):
            for s in c.get("samples", []):
                sid = s["submitter_id"]
                if len(sid) >= 15 and sid[13:15] == "01":
                    ids.add(sid[:15])
    return ids


def clinical(coh):
    data = post("cases", {
        "filters": flt([("project.project_id", f"TCGA-{coh}")]),
        "fields": "submitter_id,demographic.vital_status,diagnoses.ajcc_pathologic_stage",
        "size": 5000, "format": "JSON"})
    rec = {}
    for h in data["hits"]:
        st = [d.get("ajcc_pathologic_stage") for d in h.get("diagnoses", []) if d.get("ajcc_pathologic_stage")]
        rec[h["submitter_id"]] = (h.get("demographic", {}).get("vital_status"), st[0] if st else None)
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for coh in COHORTS:
        sets = {k: sample_set(coh, k) for k in KINDS}
        common = sets["rna"] & sets["methyl"] & sets["protein"]
        n = len(common)
        n_tr, n_va = int(n * 0.70), int(n * 0.15)
        rec = dict(cohort=coh, gdc_rna=len(sets["rna"]), gdc_methyl=len(sets["methyl"]),
                   gdc_protein=len(sets["protein"]), gdc_triple=n,
                   n_train=n_tr, n_val=n_va, n_test=n - n_tr - n_va)
        if n:
            cl = clinical(coh)
            pts = [cl.get(s[:12], (None, None)) for s in sorted(common)]
            rec["deaths"] = sum(v == "Dead" for v, _ in pts)
            known = [s for _, s in pts if s and s.startswith("Stage ") and not s.startswith("Stage X")]
            rec["stage_known"] = len(known)
            rec["stage_late"] = sum(s.startswith(("Stage III", "Stage IV")) for s in known)
        rows.append(rec)
        print(rec, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cohort_survey_gdc.tsv", sep="\t", index=False)
    print(f"saved {OUT / 'cohort_survey_gdc.tsv'}")


if __name__ == "__main__":
    sys.exit(main())
