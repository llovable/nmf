#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""최종 평가 스크립트들이 공유하는 상수와 작은 함수.

eval_final_bench / eval_survival / eval_downstream / eval_biology / eval_amplitude 가
같은 정의를 쓰도록 한 곳에 모았다. 수치 정의는 최종 표를 만든 코드와 같다.
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # mochi_code/
DATA_DIR = HERE / "processed_data"
CLINICAL_DIR = DATA_DIR / "clinical"
RESULTS_DIR = HERE / "results" / "current"

MODS = ("protein", "rna", "methyl")

# 1→1 번역 쌍 (타깃, 소스) 과 2→1 번역 쌍 (타깃, (소스, 소스))
PAIRS_1TO1 = (
    ("protein", "rna"),
    ("rna", "protein"),
    ("methyl", "rna"),
)
PAIRS_2TO1 = (
    ("protein", ("rna", "methyl")),
    ("rna", ("protein", "methyl")),
    ("methyl", ("rna", "protein")),
)
RIDGE_ALPHAS = np.logspace(-2, 3, 8)


def _get(ds, name):
    """TripleSplitDataset 에서 z 점수 행렬을 꺼낸다."""
    return {"rna": ds.rna_f, "protein": ds.prot_f, "methyl": ds.methy_f}[name]


def _obs(ds, name):
    """관측 칸 마스크. Dataset 의 m_* 는 1 = 원래 결측."""
    miss = {"rna": ds.m_rna, "protein": ds.m_prot, "methyl": ds.m_methy}[name]
    return miss < 0.5


def _stats(ds, name):
    key = {"rna": "rna", "protein": "prot", "methyl": "methy"}[name]
    mu, sd = ds.stats[key]
    return np.asarray(mu, dtype=np.float32), np.asarray(sd, dtype=np.float32)


def to_raw(z, mu, sd):
    return np.asarray(z, dtype=np.float32) * sd + mu


def masked_metrics(y_z, yhat_z, mask, mu, sd):
    """가린 칸에서만 MAE·RMSE·R²(원척도) 와 z-RMSE 를 낸다."""
    if mask.sum() == 0:
        return {k: np.nan for k in ("mae", "rmse", "r2", "z_rmse", "n_cells")}
    yt_z, yp_z = y_z[mask], yhat_z[mask]
    yt, yp = to_raw(y_z, mu, sd)[mask], to_raw(yhat_z, mu, sd)[mask]
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(yt - yp))),
        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan,
        "z_rmse": float(np.sqrt(np.mean((yt_z - yp_z) ** 2))),
        "n_cells": int(mask.sum()),
    }


def apply_zero(ytrue, masks):
    """가린 칸을 0(= z 점수의 평균)으로 둔 입력."""
    return {m: np.where(masks[m], 0.0, ytrue[m]).astype(np.float32) for m in MODS}
