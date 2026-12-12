"""Fig. 14, label-scarcity experiment (10, 25, 50 and 100% of the PEI training patches, seeds 42-44).

Inputs: results/results_scarcity_runs.csv and results/results_runs.csv. Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v3_10pt as ps
ps.standard()                                   # one text size + one legend size, Title Case bold (4 Dec 2026)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------- CONFIG ----------------
VERSION = "v6_10pt"
FIG_H_MM = 206
LEVELS = ["10%", "25%", "50%", "100%"]
N_PATCH = {"10%": 21, "25%": 54, "50%": 108, "100%": 217}           # int(frac * 217), as in v5.py
CONDS = [("PEI test", "PEI test windows"), ("ON", "Ontario windows")]
MODELS = ["AlphaEarth + XGBoost", "AlphaEarth + U-Net head", "AlphaEarth + RF",
          "Prithvi (fine-tuned)", "Prithvi (frozen)", "TerraMind (frozen)",
          "U-Net control (4 steps)", "U-Net control (1 step)"]
PAIR = ("Prithvi (fine-tuned)", "U-Net control (4 steps)")
METRIC = "Macro F1 (present)"
# ----------------------------------------

S = pd.read_csv(ps.DATA / "results_scarcity_runs.csv")
R = pd.read_csv(ps.DATA / "results_runs.csv"); R = R.assign(Labels="100%")
A = pd.concat([S[["Model short", "Labels", "Condition short", "Seed", METRIC]],
               R[R["Model short"].isin(MODELS)][["Model short", "Labels", "Condition short", "Seed", METRIC]]])
A = A[A["Condition short"].isin([c for c, _ in CONDS])]
cnt = A.groupby(["Model short", "Labels", "Condition short"]).size()
assert (cnt == 3).all(), cnt[cnt != 3]
G = A.groupby(["Model short", "Labels", "Condition short"])[METRIC].agg(["mean", "std"]).reset_index()
def g(m, L, c, k="mean"):
    return float(G[(G["Model short"] == m) & (G.Labels == L) & (G["Condition short"] == c)][k].iloc[0])

x = np.array([N_PATCH[L] for L in LEVELS], float)
fig = plt.figure(figsize=(ps.WIDTH["double"], FIG_H_MM * ps.MM))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.55, 0.62], hspace=0.66, wspace=0.18,
                      left=0.085, right=0.985, top=0.855, bottom=0.075)   # v6: top 0.87 -> 0.855, room under the 10 pt legend
lab = iter("abcdef")
plotted = []

def xaxis(ax, show=True):
    ax.set_xscale("log"); ax.set_xlim(17, 265)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(n)}\n({L})" for n, L in zip(x, LEVELS)] if show else [])
    ax.minorticks_off()
    ax.grid(axis="x", color="#E6E6E6", lw=0.4, zorder=0)

# (a, b) absolute
for k, (c, ctitle) in enumerate(CONDS):
    ax = fig.add_subplot(gs[0, k])
    for m in MODELS:
        col = ps.TIER_COLOR[ps.tier_of(m)]
        mu = np.array([g(m, L, c) for L in LEVELS]); sd = np.array([g(m, L, c, "std") for L in LEVELS])
        hl = m in PAIR
        ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.13 if hl else 0.07, lw=0, zorder=1)
        ax.plot(x, mu, ls=ps.MODEL_LS[m], color=col, lw=1.5 if hl else 0.9, marker=ps.MODEL_MARKER[m],
                ms=4.2 if hl else 3.4, mfc=col if hl else "white", mec=col, mew=0.8, zorder=3 if hl else 2)
        plotted += [[m, c, L, a, b] for L, a, b in zip(LEVELS, mu, sd)]
    xaxis(ax)
    ax.set_title(f"({next(lab)}) {ctitle}", loc="left", fontweight="bold", fontsize=ps.FS["title"], pad=8)
    ax.set_ylabel("Macro F1" if k == 0 else "")
    ax.grid(axis="y", color="#E6E6E6", lw=0.4, zorder=0)

# (c, d) paired difference Prithvi FT - U-Net 24 ch, per seed
for k, (c, ctitle) in enumerate(CONDS):
    ax = fig.add_subplot(gs[1, k])
    ax.axhline(0, color="#555555", lw=0.6, zorder=1)
    for xi, L in zip(x, LEVELS):
        p = A[(A["Model short"] == PAIR[0]) & (A.Labels == L) & (A["Condition short"] == c)].set_index("Seed")[METRIC]
        u = A[(A["Model short"] == PAIR[1]) & (A.Labels == L) & (A["Condition short"] == c)].set_index("Seed")[METRIC]
        d = (p - u).sort_index()
        mcol = ps.TIER_COLOR["Foundation (S2)"] if d.mean() > 0 else ps.TIER_COLOR["Control"]
        ax.plot([xi / 1.09, xi * 1.09], [d.mean()] * 2, color=mcol, lw=2.0, solid_capstyle="butt", zorder=3)
        ax.scatter(xi * np.array([0.95, 1.0, 1.05]), d.values, s=7, color=mcol, edgecolor="white", lw=0.3, zorder=4)
        ax.text(xi, max(d.max(), d.mean()) + 0.012, f"{d.mean():+.3f}".replace("-", "−"), ha="center", va="bottom",
                fontsize=ps.FS["small"], color=mcol)
        plotted += [["Prithvi FT - U-Net 24ch", c, L, d.mean(), d.std()]] + [["Prithvi FT - U-Net 24ch, seed " + str(s), c, L, v, None] for s, v in d.items()]
    xaxis(ax)
    ax.set_ylim(-0.12, 0.18); ax.set_yticks([-0.1, 0, 0.1])
    ax.set_title(f"({next(lab)}) {'PEI' if c == 'PEI test' else 'Ontario'}: fine-tuned Prithvi", loc="left", fontweight="bold",
                 fontsize=ps.FS["title"], pad=8)
    ax.set_ylabel("Δ Macro F1" if k == 0 else "")

# (e, f) relative to full data
for k, (c, ctitle) in enumerate(CONDS):
    ax = fig.add_subplot(gs[2, k])
    ax.axhline(100, color="#555555", lw=0.6, ls=(0, (3, 2)), zorder=1)
    for m in MODELS:
        col = ps.TIER_COLOR[ps.tier_of(m)]; hl = m in PAIR
        full = g(m, "100%", c)
        rel = np.array([100 * g(m, L, c) / full for L in LEVELS])
        ax.plot(x, rel, ls=ps.MODEL_LS[m], color=col, lw=1.5 if hl else 0.9, marker=ps.MODEL_MARKER[m],
                ms=4.2 if hl else 3.4, mfc=col if hl else "white", mec=col, mew=0.8, zorder=3 if hl else 2)
        plotted += [[m + " (% of full)", c, L, v, None] for L, v in zip(LEVELS, rel)]
    xaxis(ax)
    ax.set_ylim(60, 108); ax.set_yticks([60, 70, 80, 90, 100])
    ax.grid(axis="y", color="#E6E6E6", lw=0.4, zorder=0)
    ax.set_title(f"({next(lab)}) {ctitle}", loc="left", fontweight="bold",
                 fontsize=ps.FS["title"], pad=8)
    ax.set_ylabel("% of full-data score" if k == 0 else "")
    bottom_axes = globals().setdefault("bottom_axes", []); bottom_axes.append(ax)

# shared y for (a)/(b) not forced: ON scores are lower; keep panels readable
handles = []
for m in MODELS:
    col = ps.TIER_COLOR[ps.tier_of(m)]; hl = m in PAIR
    handles.append(Line2D([], [], ls=ps.MODEL_LS[m], color=col, lw=1.5 if hl else 0.9, marker=ps.MODEL_MARKER[m],
                          ms=4.2 if hl else 3.4, mfc=col if hl else "white", mec=col, mew=0.8, label=ps.display(m)))
handles.append(Line2D([], [], color="#BBBBBB", lw=6, alpha=0.5, label="± 1 SD over 3 seeds"))
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 0.995), ncol=3, handlelength=2.8,
           labelspacing=0.55, columnspacing=2.4, fontsize=ps.FS["small"])

# one x-axis title under (e) and (f): centred on the two panels, XGAP below the lowest tick label
fig.canvas.draw(); _R = fig.canvas.get_renderer()
_k = 25.4 / fig.dpi; H_ = FIG_H_MM
_bot = max(H_ - t.get_window_extent(_R).y0 * _k for a in bottom_axes for t in a.get_xticklabels() if t.get_text())
_l = bottom_axes[0].get_position().x0; _r = bottom_axes[1].get_position().x1
XGAP = 2.6
xt = fig.text((_l + _r) / 2, 1 - (_bot + XGAP) / H_, "PEI Training Patches (Share)", ha="center", va="top",
              fontsize=ps.TEXT_PT, fontweight="bold")
# left-axis titles: same XGAP from their tick labels, so the x and y title gaps are balanced
for _a in [a for a in fig.axes if a.get_ylabel()]:
    _g = (min(t.get_window_extent(_R).x0 for t in _a.get_yticklabels() if t.get_text()) - _a.yaxis.label.get_window_extent(_R).x1) * _k
    _a.yaxis.labelpad += (XGAP - _g) / 25.4 * 72
fig.canvas.draw()
_yl = bottom_axes[0].yaxis.label.get_window_extent(_R); _yt = min(t.get_window_extent(_R).x0 for t in bottom_axes[0].get_yticklabels() if t.get_text())
print(f"x title gap {XGAP} mm | y title gap {(_yt - _yl.x1) * _k:.2f} mm | x title bottom {H_ - xt.get_window_extent(_R).y0 * _k:.1f} of {H_} mm")

stem = "Fig14_label_scarcity"
ps.save(fig, HERE / "out", stem)
pd.DataFrame(plotted, columns=["series", "condition", "labels", "value", "sd"]).to_csv(HERE / "out" / f"{stem}_plotted_values.csv", index=False)
print("saved", stem)
