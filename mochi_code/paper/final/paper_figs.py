#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""논문용 그림. make_tables.py 가 표를 만든 뒤 같은 데이터프레임을 넘겨 부른다.

규칙
  - 방법마다 색·표식·선 모양이 고정이다 (그림이 달라져도 같은 방법은 같은 색).
  - 최종 모형(MOCHI full)만 굵게, 나머지는 얇게. 평균 대치는 회색 기준선.
  - 폭은 IEEE 두 단(7.16 in) 또는 한 단(3.5 in), 글자 7–8 pt. PNG(600 dpi)와 PDF(벡터)를 함께 저장한다.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
from matplotlib.lines import Line2D

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
W2, W1 = 7.16, 3.5          # IEEE 두 단 / 한 단 폭 (inch)

# 방법 → (색, 표식, 선 모양, 굵기, 그리는 순서). 색 순서는 색각 이상 구분 검사를 통과한 조합이다.
STYLE = {
    "MOCHI-resid":       ("#257de0", "o", "-",  2.0, 9),
    "MIMIR":             ("#f47230", "s", "-",  1.1, 7),
    "MOCHI":             ("#6a4ce2", "D", "--", 1.1, 8),
    "softImpute-concat": ("#f2a600", "^", "-",  1.1, 5),
    "Ridge-2to1":        ("#008a17", "v", "-",  1.1, 6),
    "PIMMS-DAE":         ("#ee7fac", "P", "-",  1.1, 4),
    "OmicsNMF-official": ("#00a3b4", "X", "-",  1.1, 4),
    "mean":              ("#9a9a9a", "",  ":",  1.1, 3),
}
MOD_STYLE = {"protein": ("#257de0", "o"), "rna": ("#f47230", "s"), "methyl": ("#00b894", "^")}
COH_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ee7fac", "#008a17", "#ec4647"]
STAGE_STYLE = {"c0": ("#9a9a9a", "s", "--"), "c1": ("#f47230", "^", "-"), "c2": ("#257de0", "o", "-")}


def use_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.titleweight": "bold", "axes.titlepad": 4,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
    })


def save(fig, path_png):
    fig.savefig(path_png, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path_png.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _line(ax, x, y, sd, key, label):
    c, mk, ls, lw, z = STYLE[key]
    if sd is not None and np.isfinite(np.asarray(sd, dtype=float)).any():
        ax.errorbar(x, y, yerr=np.nan_to_num(np.asarray(sd, dtype=float)), fmt="none", ecolor=c,
                    elinewidth=0.7, capsize=1.3, capthick=0.7, zorder=z)
    ax.plot(x, y, ls=ls, lw=lw, color=c, marker=mk or None, ms=4.2 if lw > 1.5 else 3.4,
            mfc=c, mec="white", mew=0.6, label=label, zorder=z, clip_on=True)


def _grid(n, ncol=None):
    """암종 n 개를 놓을 (행 수, 열 수). 다섯 개까지는 한 줄, 그보다 많으면 네 열로 접는다."""
    ncol = ncol or (n if n <= 5 else 4)
    return int(np.ceil(n / ncol)), ncol


def rate_curves(bench, cohs, coh_label, method_label, out, ymax=1.06, mechs=None, show=None):
    """칸 결측: 결측률에 따른 z-RMSE. 기전마다 한 묶음(암종이 많으면 여러 줄), 열 = 암종."""
    mechs = mechs or [m for m in ("mcar", "mnar") if m in set(bench.mechanism)]
    mech_name = {"mcar": "MCAR", "mnar": "Rank-based MNAR", "lod": "Detection-limit MNAR"}
    nr, nc = _grid(len(cohs))
    wrapped = nr > 1
    fig, axes = plt.subplots(len(mechs) * nr, nc, figsize=(W2, 1.75 * len(mechs) * nr + 0.5),
                             sharex=True, sharey=True, squeeze=False)
    show = show or ["mean", "PIMMS-DAE", "softImpute-concat", "Ridge-2to1", "MIMIR", "MOCHI", "MOCHI-resid"]
    lo, hi = 1.0, 0.0
    for i, mech in enumerate(mechs):
        for j, c in enumerate(cohs):
            ax = axes[i * nr + j // nc, j % nc]
            sub = bench[(bench.cohort == coh_label[c]) & (bench.mechanism == mech) & (bench.modality == "avg")]
            for m in show:
                s = sub[sub.method == m].sort_values("rate")
                if not len(s):
                    continue
                _line(ax, s.rate.values, s.z_rmse.values, s.z_sd.values, m, method_label.get(m, m))
                lo, hi = min(lo, s.z_rmse.min()), max(hi, s.z_rmse.max())
            if wrapped:
                ax.set_title(f"{coh_label[c]} · {mech_name[mech]}" if len(mechs) > 1 else coh_label[c],
                             fontsize=7.5)
            elif i == 0:
                ax.set_title(coh_label[c])
            if j % nc == 0:
                ax.set_ylabel("z-RMSE" if wrapped else f"{mech_name[mech]}\nz-RMSE")
            ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
            ax.set_xticklabels(["10%", "30%", "50%", "70%", "90%"])
            ax.set_xlim(0.04, 0.96)
        for j in range(len(cohs), nr * nc):
            axes[i * nr + j // nc, j % nc].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Missing rate")
    lo = np.floor(lo * 20) / 20
    top = ymax if ymax is not None else np.ceil(hi * 20) / 20 + 0.02
    step = 0.1 if top - lo < 0.75 else 0.2
    for ax in axes.ravel():
        ax.set_ylim(lo, top)
        ax.set_yticks(np.arange(np.ceil(lo * 10) / 10, top, step))
    order = [m for m in ["MOCHI-resid", "MOCHI", "MIMIR", "Ridge-2to1", "OmicsNMF-official", "softImpute-concat", "PIMMS-DAE", "mean"] if m in show]
    hs = [Line2D([], [], color=STYLE[m][0], ls=STYLE[m][2], lw=STYLE[m][3], marker=STYLE[m][1] or None,
                 ms=4, mec="white", mew=0.6, label=method_label.get(m, m)) for m in order]
    fig.legend(handles=hs, loc="upper center", ncol=len(hs), bbox_to_anchor=(0.5, 1.0),
               handlelength=2.2, columnspacing=1.3, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()), w_pad=0.6, h_pad=0.8)
    save(fig, out)


def block_dots(bench, cohs, coh_label, method_label, mod_label, mods, out):
    """블록 결측: 방법(행)별 z-RMSE 점그림. 색·표식 = 가린 오믹스, 열 = 암종."""
    show = ["mean", "TOBMI-2to1", "PIMMS-DAE", "OmicsNMF-official", "OmiTrans-official",
            "Ridge-2to1", "MIMIR", "MOCHI", "MOCHI-resid"]
    b = bench[(bench.mechanism == "block") & (bench.modality == bench.missing)]
    rows = [m for m in show if m in set(b.method)]
    nr, nc = _grid(len(cohs))
    fig, axes = plt.subplots(nr, nc, figsize=(W2, nr * (0.24 * len(rows) + 0.55) + 0.4), sharey=True, sharex=True, squeeze=False)
    for ax in axes.ravel()[len(cohs):]:
        ax.set_visible(False)
    left = axes[:, 0]
    bottom = axes[-1]
    axes = axes.ravel()
    y = {m: i for i, m in enumerate(rows)}
    for j, c in enumerate(cohs):
        ax = axes[j]
        sub = b[b.cohort == coh_label[c]]
        ax.axhspan(y["MOCHI-resid"] - 0.5, y["MOCHI-resid"] + 0.5, color="#257de0", alpha=0.07, lw=0, zorder=0)
        ax.axvline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        for m in rows:
            s = sub[sub.method == m].set_index("missing").reindex(mods)
            if s.z_rmse.notna().any():
                ax.plot([s.z_rmse.min(), s.z_rmse.max()], [y[m], y[m]], color="#c9c9c9", lw=1.0, zorder=2)
            for mod in mods:
                if not np.isfinite(s.z_rmse.get(mod, np.nan)):
                    continue
                col, mk = MOD_STYLE[mod]
                sd = s.z_sd.get(mod, np.nan)
                if np.isfinite(sd) and sd > 0:
                    ax.plot([s.z_rmse[mod] - sd, s.z_rmse[mod] + sd], [y[m], y[m]], color=col, lw=1.6,
                            alpha=0.45, solid_capstyle="butt", zorder=3)
                ax.plot(s.z_rmse[mod], y[m], mk, color=col, ms=4.6, mec="white", mew=0.6, zorder=4)
        ax.set_title(coh_label[c])
        if ax in bottom:
            ax.set_xlabel("Block z-RMSE")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    for ax0 in left:
        ax0.set_yticks(range(len(rows)))
        labs = ax0.set_yticklabels([method_label.get(m, m) for m in rows])
        for t, m in zip(labs, rows):
            if m == "MOCHI-resid":
                t.set_fontweight("bold")
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    hs = [Line2D([], [], color=MOD_STYLE[m][0], marker=MOD_STYLE[m][1], ls="", ms=5, mec="white", mew=0.6,
                 label=f"{mod_label[m]} missing") for m in mods]
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6,
               handletextpad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / fig.get_figheight()), w_pad=0.8)
    save(fig, out)


def cell_ladder(cr, cohs, coh_label, out):
    """칸 사다리: c0(평균 융합) 대비 c1·c2 의 z-RMSE 변화 (같은 시드끼리 뺀 값, 평균 ± 시드 표준편차).

    세 단계의 절대값은 0.01 안쪽으로 겹쳐 선이 구분되지 않으므로 c0 과의 차이를 그린다.
    """
    names = {"c1": "+ cell attention (c1)", "c2": "+ content tokens (c2)"}
    nr, nc = _grid(len(cohs))
    fig, axes = plt.subplots(nr, nc, figsize=(W2, 1.75 * nr + 0.5), sharey=True, sharex=True, squeeze=False)
    for ax in axes.ravel()[len(cohs):]:
        ax.set_visible(False)
    left, bottom = axes[:, 0], axes[-1]
    axes = axes.ravel()
    for j, c in enumerate(cohs):
        ax = axes[j]
        w = cr[cr.cohort == c].pivot_table(index=["seed", "rate"], columns="stage", values="cell_avg")
        ax.axhline(0, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        for st in ("c1", "c2"):
            if st not in w or "c0" not in w:
                continue
            g = (w[st] - w["c0"]).groupby("rate").agg(["mean", "std"])
            col, mk, ls = STAGE_STYLE[st]
            ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), fmt="none", ecolor=col, elinewidth=0.7,
                        capsize=1.3, capthick=0.7, zorder=3)
            ax.plot(g.index, g["mean"], ls=ls, lw=2.0 if st == "c2" else 1.1, color=col, marker=mk,
                    ms=4.2 if st == "c2" else 3.6, mec="white", mew=0.6, label=names[st], zorder=4)
        ax.set_title(coh_label[c])
        if ax in bottom:
            ax.set_xlabel("Missing rate")
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); ax.set_xticklabels(["10%", "30%", "50%", "70%", "90%"])
        ax.set_xlim(0.04, 0.96)
    for ax0 in left:
        ax0.set_ylabel("\u0394 z-RMSE vs. c0")
    h, l = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, lw=0.8, ls=(0, (4, 3)))); l.append("Mean fusion (c0)")
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / fig.get_figheight()), w_pad=0.6)
    save(fig, out)


def nsweep(ns, cohs, coh_label, ntrain, out):
    """학습 환자 수에 따른 블록 z-RMSE. 선 끝에 암종 이름을 직접 적는다."""
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    b = ns[(ns.mechanism == "block") & (ns.modality == ns.missing) & ns.method.isin(["n100", "n200", "n300", "full"])]
    ends = []
    for k, c in enumerate(cohs):
        sub = b[b.cohort == coh_label[c]].groupby("method").agg(z=("z_rmse", "mean"), sd=("z_model_sd", "mean")).reset_index()
        if not len(sub):
            continue
        sub["n"] = [ntrain[coh_label[c]] if m == "full" else int(m[1:]) for m in sub.method]
        sub = sub.sort_values("n")
        col = COH_COLORS[k % len(COH_COLORS)]
        ax.errorbar(sub.n, sub.z, yerr=sub.sd.fillna(0), fmt="none", ecolor=col, elinewidth=0.7, capsize=1.3, capthick=0.7)
        ax.plot(sub.n, sub.z, "-o", color=col, lw=1.6, ms=4, mec="white", mew=0.6)
        ends.append([sub.n.iloc[-1], sub.z.iloc[-1], coh_label[c], col])
    # 끝 이름표가 겹치지 않게 세로로 벌린다
    ends.sort(key=lambda e: e[1])
    y0, y1 = ax.get_ylim()
    gap = (y1 - y0) * 0.055
    ypos = []
    for e in ends:
        ypos.append(e[1] if not ypos else max(e[1], ypos[-1] + gap))
    xmax = max(e[0] for e in ends)
    for e, yp in zip(ends, ypos):
        ax.annotate(e[2], xy=(e[0], e[1]), xytext=(e[0] + 0.03 * xmax, yp), va="center", ha="left",
                    fontsize=7.5, color=INK, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=e[3], lw=0.8, shrinkA=0, shrinkB=2))
        ax.plot([e[0] + 0.012 * xmax], [yp], marker="s", ms=0)  # 축 범위 확보용
    ax.set_xlim(right=xmax * 1.17)
    ax.set_xlabel("Training patients"); ax.set_ylabel("Block z-RMSE (test, mean of 3 omics)")
    fig.tight_layout()
    save(fig, out)


def size_vs_error(pts, method_label, out):
    """암종 간: 학습 환자 수 순으로 늘어놓은 암종(가로)과 전체 학습 집합에서의 블록 z-RMSE(세로).

    pts 열 = cohort, n, method, z. 환자 수가 비슷한 암종이 겹치지 않도록 가로축은 순서 척도로 두고
    눈금에 환자 수를 함께 적는다.
    """
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    order = ["Ridge-2to1", "MIMIR", "MOCHI-resid"]
    cohs = pts.drop_duplicates("cohort").sort_values("n")
    xpos = {c: i for i, c in enumerate(cohs.cohort)}
    for c, g in pts.groupby("cohort"):
        ax.plot([xpos[c]] * 2, [g.z.min(), g.z.max()], color="#c9c9c9", lw=1.0, zorder=1)
    for m in order:
        g = pts[pts.method == m]
        c, mk, _, lw, z = STYLE[m]
        ax.plot(g.cohort.map(xpos), g.z, ls="", marker=mk, color=c, ms=5.2 if m == "MOCHI-resid" else 4.4,
                mec="white", mew=0.6, label=method_label.get(m, m), zorder=z)
    ax.set_xticks(range(len(cohs)))
    ax.set_xticklabels([f"{c}\n{n}" for c, n in zip(cohs.cohort, cohs.n)], fontsize=6.5)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Cohort (number of training patients, ascending)")
    ax.set_ylabel("Block z-RMSE (test, mean of 3 omics)")
    ax.margins(x=0.06, y=0.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout()
    save(fig, out)
