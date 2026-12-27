#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MCAR / MNAR 칸 마스크. MNAR는 MIMIR `_make_mask_low_vals`(순위 역가중)와 같다.

lod_mask 는 검출 한계형 MNAR: 특징마다 낮은 쪽 rate 비율을 전부 가린다."""

import numpy as np


def mcar_mask(obs, rate, rng):
    """관측 칸 중 rate 비율을 균등하게 고른다."""
    cand = np.flatnonzero(np.asarray(obs, dtype=bool).ravel())
    n = int(len(cand) * rate)
    mask = np.zeros(obs.shape, dtype=bool)
    if n <= 0 or len(cand) == 0:
        return mask
    chosen = rng.choice(cand, size=n, replace=False)
    mask.ravel()[chosen] = True
    return mask


def mnar_mask(X, obs, rate, rng, alpha=1.0, eps=1e-12):
    """낮은 값일수록 가릴 확률이 높다 (MIMIR rank-inverse, 비복원 K개)."""
    eligible = np.asarray(obs, dtype=bool) & np.isfinite(X)
    idx = np.flatnonzero(eligible.ravel())
    mask = np.zeros(X.shape, dtype=bool)
    if idx.size == 0:
        return mask
    k = int(np.floor(rate * idx.size))
    if k <= 0:
        return mask
    v = np.asarray(X, dtype=np.float64).ravel()[idx]
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(order.size)
    low_score = (order.size - 1 - ranks).astype(np.float64)
    low_score = low_score / max(1.0, (order.size - 1))
    w = (low_score + eps) ** alpha
    w = w / w.sum()
    chosen = rng.choice(idx, size=k, replace=False, p=w)
    mask.ravel()[chosen] = True
    return mask


def lod_mask(X, obs, rate, rng=None):
    """검출 한계형: 특징(열)마다 관측 칸 중 값이 낮은 쪽 floor(rate * n) 개를 전부 가린다.

    기준값은 넘겨받은 분할(X) 자체의 특징별 분위수다. 원래 비어 있던 칸은 분위수 계산과
    후보에서 빠진다. 규칙이 결정적이므로 rng 는 값이 같은 칸의 순서를 정할 때만 쓴다.
    """
    X = np.asarray(X, dtype=np.float64)
    eligible = np.asarray(obs, dtype=bool) & np.isfinite(X)
    mask = np.zeros(X.shape, dtype=bool)
    tie = rng.random(X.shape) if rng is not None else np.zeros(X.shape)
    for j in range(X.shape[1]):
        rows = np.flatnonzero(eligible[:, j])
        k = int(np.floor(rate * rows.size))
        if k <= 0:
            continue
        order = np.lexsort((tie[rows, j], X[rows, j]))      # 값 오름차순, 동점은 tie 순
        mask[rows[order[:k]], j] = True
    return mask


def lod_global_mask(X_raw, obs, rate):
    """검출 한계형, 층 전체 기준값: 층의 관측 칸 전체에서 원척도 값의 rate 분위수를
    하나 잡고 그보다 낮은 칸을 모두 가린다. 평균이 낮은 특징은 통째로 가려질 수 있다.
    결정적이다 (동점은 가리지 않는 쪽)."""
    X_raw = np.asarray(X_raw, dtype=np.float64)
    eligible = np.asarray(obs, dtype=bool) & np.isfinite(X_raw)
    mask = np.zeros(X_raw.shape, dtype=bool)
    if not eligible.any() or rate <= 0:
        return mask
    thr = np.quantile(X_raw[eligible], rate)
    mask[eligible & (X_raw < thr)] = True
    return mask


def lod_train_mask(X, obs, X_train, obs_train, rate):
    """검출 한계형, 학습 분할 기준값: 특징마다 학습 분할 관측값의 rate 분위수를 기준으로
    잡고, 평가 분할에서 그보다 낮은 칸을 가린다. 실제 가려지는 비율은 rate 와 조금 다르다.
    결정적이다."""
    X = np.asarray(X, dtype=np.float64)
    Xt = np.asarray(X_train, dtype=np.float64).copy()
    Xt[~(np.asarray(obs_train, dtype=bool) & np.isfinite(Xt))] = np.nan
    thr = np.nanquantile(Xt, rate, axis=0)                  # 특징별 기준값
    eligible = np.asarray(obs, dtype=bool) & np.isfinite(X)
    return eligible & (X < thr[None, :])


def lod_soft_mask(X, obs, rate, rng, tau=0.5):
    """검출 한계형, 확률적 경계: lod_mask 와 같되 순위를 매기기 전에 값에
    N(0, tau²) 잡음을 더한다 (X 는 z 점수이므로 tau 는 학습 분할 SD 단위).
    특징마다 가려지는 칸 수는 lod_mask 와 같고, 경계 근처에서만 선택이 흔들린다."""
    X = np.asarray(X, dtype=np.float64)
    return lod_mask(X + rng.normal(0.0, tau, size=X.shape), obs, rate, rng)


def block_mask(obs):
    """해당 모달리티의 관측 칸 전부."""
    return np.asarray(obs, dtype=bool).copy()
