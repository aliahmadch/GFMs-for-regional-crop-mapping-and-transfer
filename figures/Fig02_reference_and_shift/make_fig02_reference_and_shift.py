"""Fig. 2, reference data and crop-calendar shift.

Inputs: fig2_reference_data.csv and data/fig2_profiles.csv (from fig2_prepare_profiles.py). Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v3_10pt as ps   # 10 pt standard, 6 Dec 2026 
ps.standard()                                   # one text size + one legend size (4 Dec 2026)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ---------------- CONFIG ----------------
VERSION = "v7_10pt"
FIG_H_MM = 168
REGION_COLOR = {"PEI": "#1A1A1A", "NB": "#2C7BB6", "ON": "#C0392B"}
REGION_NAME = {"PEI": "PEI (training region)", "NB": "New Brunswick", "ON": "Ontario"}
NB_SCORED = {"Pasture and Forages", "Corn for Grain"}      # NB is only scored on these classes
DATE_MID = ["21\nMay", "2\nJul", "13\nAug", "25\nSep"]          # mid-points of the 42-day composites
POINT_RULE = 20                                             # classes with fewer points are not scored
CLASSES = list(ps.CLASS_COLOR)
TITLE_CASE = {"Potatoes": "Potatoes", "Pasture and Forages": "Pasture and Forages", "Barley": "Barley",
              "Corn for Grain": "Corn for Grain", "Wheat": "Wheat"}
TWO_LINE = {"Pasture and Forages": "Pasture and\nForages", "Corn for Grain": "Corn for\nGrain"}
CLASS_LABEL = {"Potatoes": "Potatoes", "Pasture and Forages": "Pasture and forages", "Barley": "Barley",
               "Corn for Grain": "Corn for grain", "Wheat": "Wheat"}
# ----------------------------------------

cnt = pd.read_csv(HERE / "fig2_reference_data.csv")
cnt["class"] = cnt["class"].str.replace("Pasture and forages", "Pasture and Forages").str.replace("Corn for grain", "Corn for Grain")
prof = pd.read_csv(HERE / "data" / "fig2_profiles.csv")

fig = plt.figure(figsize=(ps.WIDTH["double"], FIG_H_MM * ps.MM))
top = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], left=0.112, right=0.985, top=0.950, bottom=0.690, wspace=0.42)
bot = fig.add_gridspec(1, 5, left=0.065, right=0.972, top=0.425, bottom=0.135, wspace=0.30)   # v7: more space between c-g

# (a) class composition of labelled pixels
ax = fig.add_subplot(top[0, 0])
sets = ["PEI training", "PEI test", "NB windows", "ON windows"]
a = cnt[cnt.panel == "a"].pivot_table(index="set", columns="class", values="count").loc[sets, CLASSES]
share = a.div(a.sum(1), axis=0) * 100
y = np.arange(len(sets))[::-1]
left = np.zeros(len(sets))
for c in CLASSES:
    ax.barh(y, share[c].values, left=left, height=0.62, color=ps.CLASS_COLOR[c], lw=0.4, ec="white")
    for yi, l, w in zip(y, left, share[c].values):
        if w >= 7: ax.text(l + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=ps.FS["tiny"], color="#111111")
    left += share[c].values
for yi, s in zip(y, sets):
    ax.text(101.5, yi, f"{a.loc[s].sum() / 1e6:.2f} M", va="center", fontsize=ps.FS["tiny"], color="#444444")
ax.set_yticks(y); ax.set_yticklabels(sets); ax.set_xlim(0, 100); ax.set_xlabel("Share of labelled pixels (%)")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ps.panel_title(ax, "a", "Labelled ACI Pixels", pad=8)

# (b) field points: bubble matrix, number inside, hollow = below the point rule
ax = fig.add_subplot(top[0, 1])
b = cnt[cnt.panel == "b"].pivot_table(index="set", columns="class", values="count").loc[["PEI", "NB", "ON"], CLASSES]
yy = np.arange(3)[::-1]
smax = b.values.max()
for i, r in enumerate(b.index):
    for j, c in enumerate(CLASSES):
        n = int(b.loc[r, c])
        if n == 0:
            ax.text(j, yy[i], "0", ha="center", va="center", fontsize=ps.FS["tiny"], color="#9A9A9A"); continue
        size = 30 + 520 * np.sqrt(n / smax)
        scored = n >= POINT_RULE and not (r == "NB" and c not in NB_SCORED)
        ax.scatter(j, yy[i], s=size, color=ps.CLASS_COLOR[c] if scored else "white", ec=ps.CLASS_COLOR[c], lw=0.9, zorder=3)
        ax.text(j, yy[i] - (0 if size > 120 else 0.33), f"{n:,}", ha="center", va="center", fontsize=ps.FS["tiny"],
                color="#111111", zorder=4)
ax.set_xticks([])                                # v7: class names come from the Crop Class legend
ax.set_yticks(yy); ax.set_yticklabels(["PEI", "NB", "ON"]); ax.set_xlim(-0.6, 4.6); ax.set_ylim(-0.7, 2.6)
for s in ("left", "bottom"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ps.panel_title(ax, "b", "AAFC Field-survey Points", pad=8)

# (c-g) NDVI profiles
nd = prof[prof["index"] == "NDVI"]
x = np.arange(4)
axes = []
for k, c in enumerate(CLASSES):
    ax = fig.add_subplot(bot[0, k], sharey=axes[0] if axes else None); axes.append(ax)
    for r in ["PEI", "NB", "ON"]:
        if r == "NB" and c not in NB_SCORED: continue
        d = nd[(nd.region == r) & (nd["class"] == c)].sort_values("date_idx")
        if d.empty: continue
        col = REGION_COLOR[r]
        ax.fill_between(x, d.q25, d.q75, color=col, alpha=0.13, lw=0)
        ax.plot(x, d.q50, color=col, lw=1.3, marker="o", ms=2.6, mec="white", mew=0.4, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(DATE_MID, rotation=0, fontsize=ps.FS["tiny"])
    ax.set_xlim(-0.25, 3.25); ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#E3E3E3", lw=0.4)
    ps.panel_title(ax, "cdefg"[k], TWO_LINE.get(c, TITLE_CASE[c]), pad=8)
    if k == 0: ax.set_ylabel("NDVI (median, IQR)")
    else: plt.setp(ax.get_yticklabels(), visible=False)

h = [Patch(color=ps.CLASS_COLOR[c], label=CLASS_LABEL[c]) for c in CLASSES]
L1 = fig.legend(handles=h, loc="center", bbox_to_anchor=(0.575, 0.5465), ncol=5, handlelength=1.2, columnspacing=1.8,
                frameon=False)
h2 = [Line2D([], [], color=REGION_COLOR[r], lw=1.3, marker="o", ms=2.6, label=REGION_NAME[r]) for r in REGION_COLOR]
L2 = fig.legend(handles=h2, loc="center", bbox_to_anchor=(0.575, 0.028), ncol=3, handlelength=1.8, columnspacing=1.8,
                frameon=False)                    # v7: region legend under (c-g); open-circle entry removed (caption explains)
fig.canvas.draw()
for L, word in ((L1, "Crop Class"), (L2, "Region")):
    bb = L.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(bb.x0 - 0.006, (bb.y0 + bb.y1) / 2, word, ha="right", va="center", fontweight="bold")
fig.add_artist(plt.Line2D([0.02, 0.985], [0.585, 0.585], color="#D5D5D5", lw=0.5, transform=fig.transFigure))
fig.add_artist(plt.Line2D([0.02, 0.985], [0.508, 0.508], color="#D5D5D5", lw=0.5, transform=fig.transFigure))

stem = "Fig02_reference_and_shift"
ps.save(fig, HERE / "out", stem)
print("saved", stem)
