#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hinh 3: calibration tren tap kiem tra, hai o rieng cho hai mo hinh."""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10.6, "axes.labelsize": 10.6,
                     "xtick.labelsize": 9.8, "ytick.labelsize": 9.8})

tep, ra = sys.argv[1], sys.argv[2]
d = pd.read_csv(tep, encoding="utf-8-sig")
y = (1 - d["bo_han"]).to_numpy()
nen = y.mean()

def duong(p, n=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), n, labels=False)
    xs, ys, es = [], [], []
    for i in range(n):
        m = q == i
        xs.append(p[m].mean()); ys.append(y[m].mean())
        es.append(1.96 * np.sqrt(y[m].mean() * (1 - y[m].mean()) / m.sum()))
    return np.array(xs), np.array(ys), np.array(es)

LIM = 0.45
fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.15), sharex=True, sharey=True)
cau_hinh = [("(a) Logistic regression", "diem_lr", "#1f4e79", "o"),
            ("(b) LightGBM",            "diem_lgb", "#c0504d", "s")]

for ax, (ten, cot, mau, dang) in zip(axes, cau_hinh):
    ax.plot([0, LIM], [0, LIM], color="#9a9a9a", lw=1.35, ls="--", zorder=1,
            label="Perfect calibration")
    ax.axhline(nen, color="#c4c4c4", lw=1.1, ls=":", zorder=1,
               label=f"Base rate ({nen:.3f})" if cot == "diem_lgb" else None)
    x, yy, e = duong(d[cot].to_numpy())
    ax.errorbar(x, yy, yerr=e, fmt=dang + "-", color=mau, ms=3.8, lw=1.5,
                capsize=3.0, elinewidth=1.15, zorder=3)
    # danh dau do lech o decile cao nhat
    ax.annotate("", xy=(x[-1], yy[-1]), xytext=(x[-1], x[-1]),
                arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.05, shrinkA=0, shrinkB=0))
    ax.text(x[-1] + .014, (yy[-1] + x[-1]) / 2, f"{x[-1] - yy[-1]:.3f}",
            ha="left", va="center", fontsize=9.8, color="#333333")
    ax.set_title(ten, fontsize=11.6, pad=7)
    ax.set_xlabel("Mean predicted probability")
    ax.set_xlim(0, LIM); ax.set_ylim(0, LIM)
    ax.set_xticks(np.arange(0, LIM + .01, .1)); ax.set_yticks(np.arange(0, LIM + .01, .1))
    ax.set_aspect("equal")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(alpha=.2, lw=.7)
    ax.plot([], [])

axes[0].set_ylabel("Observed fraction of deferrals")
axes[1].spines["left"].set_visible(False)
axes[1].tick_params(axis="y", length=0)
for ax, chu in zip(axes, ["Perfect calibration", f"Base rate ({nen:.3f})"]):
    h, l = ax.get_legend_handles_labels()
    k = [i for i, t in enumerate(l) if t == chu]
    if k:
        ax.legend([h[k[0]]], [chu], loc="upper left", frameon=False, fontsize=9.6,
                  handlelength=1.8, borderpad=.2, labelcolor="#6a6a6a")
fig.tight_layout(w_pad=1.6)
os.makedirs(os.path.dirname(ra), exist_ok=True)
fig.savefig(ra, bbox_inches="tight")
print("Da ve:", ra)
for ten, cot, _, _ in cau_hinh:
    x, yy, _ = duong(d[cot].to_numpy())
    print(f"  {ten:24} decile cao nhat: du doan {x[-1]:.3f} | quan sat {yy[-1]:.3f} | lech {x[-1]-yy[-1]:.3f}")
