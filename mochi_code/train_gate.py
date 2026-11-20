#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
학습·평가가 함께 쓰는 데이터셋과 NMF 사전.

- TripleSplitDataset: gate_<coh>/ 의 세 오믹스 표를 분할별로 읽는다.
- build_nmf_basis / nmf_coefficients / nmf_recon_loss: 고정 NMF 사전과 그 손실.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from sklearn.decomposition import NMF


def build_nmf_basis(X, k=20, ridge=1e-3, device="cpu"):
    """z-score 행렬 [n, p]를 비음수화한 뒤 고정 NMF 사전 H를 만든다."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0)
    mins = X.min(axis=0, keepdims=True)
    shift = np.where(mins < 0, -mins, 0.0)
    Xnn = np.clip(X + shift + 1e-8, 1e-8, None)
    k = int(max(2, min(k, Xnn.shape[0] - 1, Xnn.shape[1])))
    model = NMF(n_components=k, init="nndsvda", random_state=1111, max_iter=500)
    model.fit(Xnn)
    H = model.components_  # [k, p]
    Ht = torch.tensor(H, dtype=torch.float32, device=device)
    HHt_inv = torch.linalg.inv(Ht @ Ht.T + ridge * torch.eye(k, device=device))
    shift_t = torch.tensor(shift.squeeze(0), dtype=torch.float32, device=device)
    Xnn_t = torch.tensor(Xnn, dtype=torch.float32, device=device)
    w_mean = torch.relu(Xnn_t @ Ht.T @ HHt_inv).mean(0)
    return {"H": Ht, "HHt_inv": HHt_inv, "shift": shift_t, "w_mean": w_mean}


def nmf_coefficients(Y, basis, nonneg=True):
    """예측 Y의 NMF 계수 W. FrozenNMF.encode와 **같은** 정의를 쓴다.

    nonneg=False면 능형 최소제곱 해를 그대로 쓰므로 W에 음수가 섞이고,
    이 경우 아래 손실은 NMF가 아니라 span(H)로의 선형 사영(=저랭크 부분공간
    정규화)이 된다. 비음수성이 NMF 해석의 근거이므로 기본값은 True다.
    """
    Ys = torch.clamp(Y + basis["shift"], min=1e-8)
    W = (Ys @ basis["H"].T) @ basis["HHt_inv"]
    if nonneg:
        W = torch.nn.functional.relu(W)
    return W, Ys


def nmf_recon_loss(Y, basis, nonneg=True):
    W, Ys = nmf_coefficients(Y, basis, nonneg=nonneg)
    rec = W @ basis["H"]
    return torch.nn.functional.mse_loss(rec, Ys)


def _zscore(df, mu, sd):
    z = (df - mu) / sd
    return z


class TripleSplitDataset(Dataset):
    def __init__(self, data_dir, split, stats=None):
        data_dir = Path(data_dir)
        rna = pd.read_csv(data_dir / f"rna.{split}.tsv", sep="\t", index_col=0).T.astype(np.float32)
        prot = pd.read_csv(data_dir / f"protein.{split}.tsv", sep="\t", index_col=0).T.astype(np.float32)
        methy = pd.read_csv(data_dir / f"methy.{split}.tsv", sep="\t", index_col=0).T.astype(np.float32)
        idx = rna.index.intersection(prot.index).intersection(methy.index)
        rna, prot, methy = rna.loc[idx], prot.loc[idx], methy.loc[idx]

        if stats is None:
            def _mu_sd(df):
                mu = df.mean(axis=0)
                sd = df.std(axis=0).replace(0.0, 1.0)
                sd = sd.fillna(1.0)
                return mu, sd
            stats = {
                "rna": _mu_sd(rna),
                "prot": _mu_sd(prot),
                "methy": _mu_sd(methy),
            }
        self.stats = stats
        rna = _zscore(rna, *stats["rna"])
        prot = _zscore(prot, *stats["prot"])
        methy = _zscore(methy, *stats["methy"])

        self.m_rna = rna.isna().to_numpy(np.float32)
        self.m_prot = prot.isna().to_numpy(np.float32)
        self.m_methy = methy.isna().to_numpy(np.float32)
        self.rna_f = rna.fillna(0.0).to_numpy(np.float32)
        self.prot_f = prot.fillna(0.0).to_numpy(np.float32)
        self.methy_f = methy.fillna(0.0).to_numpy(np.float32)

    def __len__(self):
        return self.rna_f.shape[0]

    def __getitem__(self, i):
        return {
            "x_rna": torch.from_numpy(self.rna_f[i]),
            "x_prot": torch.from_numpy(self.prot_f[i]),
            "x_methy": torch.from_numpy(self.methy_f[i]),
            "m_rna": torch.from_numpy(self.m_rna[i]),
            "m_prot": torch.from_numpy(self.m_prot[i]),
            "m_methy": torch.from_numpy(self.m_methy[i]),
        }
