"""Fig. 11, domain shift in the Sentinel-2 and AlphaEarth feature spaces.

Inputs: data/fig5_umap.csv and data/fig5_shift.csv (fig5_prepare_shift.py). Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v3_10pt as ps
ps.standard()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------- CONFIG ----------------
VERSION = "v4_10pt"
FIG_H_MM = 166
SPACES = ["Sentinel-2", "AlphaEarth"]
SPACE_COLOR = {"Sentinel-2": "#E69F00", "AlphaEarth": ps.TIER_COLOR["AlphaEarth"]}
CLASSES = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
CLASS_SHORT = {"Potatoes": "Potatoes", "Pasture and Forages": "Pasture and\nforages", "Barley": "Barley",
               "Corn for Grain": "Corn for\ngrain", "Wheat": "Wheat"}
PT = 0.6                                       # marker size (points^2) in the UMAP panels
# layout (figure fractions)
L, R = 0.118, 0.985                            # left/right edges of the panel area
TOP_T, TOP_B = 0.945, 0.625                    # UMAP row
BOT_T, BOT_B = 0.400, 0.110                    # dumbbell row
# ----------------------------------------

U = pd.read_csv(HERE / "data" / "fig5_umap.csv")
SH = pd.read_csv(HERE / "data" / "fig5_shift.csv")

fig = plt.figure(figsize=(ps.WIDTH["double"], FIG_H_MM * ps.MM))
top = fig.add_gridspec(1, 4, wspace=0.10, left=L, right=R, top=TOP_T, bottom=TOP_B)
bot = fig.add_gridspec(1, 2, wspace=0.42, left=L, right=R, top=BOT_T, bottom=BOT_B)
labels = iter("abcdef")

for s_i, space in enumerate(SPACES):
    d = U[U["space"] == space]
    xl = (d.u1.min() - 0.5, d.u1.max() + 0.5); yl = (d.u2.min() - 0.5, d.u2.max() + 0.5)
    for r_i, (region, r_name) in enumerate([("PEI", "PEI"), ("ON", "Ontario")]):
        ax = fig.add_subplot(top[0, 2 * s_i + r_i])
        bg = d[d.region != region]
        ax.scatter(bg.u1, bg.u2, s=PT, c="#E3E3E3", lw=0, rasterized=True, zorder=1)
        fg = d[d.region == region].sample(frac=1.0, random_state=0)          # shuffled: no class drawn on top
        ax.scatter(fg.u1, fg.u2, s=PT, c=fg["class"].map(ps.CLASS_COLOR), lw=0, alpha=0.75, rasterized=True, zorder=2)
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#9A9A9A")
        ax.set_title(f"({next(labels)}) {space}, {r_name}", loc="left", fontsize=ps.TEXT_PT, fontweight="bold", pad=6)
        if s_i == 0 and r_i == 0:
            ax.set_ylabel("UMAP 2", labelpad=6)
        ax.set_xlabel("")
# shared x-axis title, written once under the four UMAP panels
fig.text((L + R) / 2, TOP_B - 0.012, "UMAP 1", ha="center", va="top", fontsize=ps.TEXT_PT, fontweight="bold")

def dumbbell(ax, col, title, ref_col=None, xlim=None):
    ypos = np.arange(len(CLASSES))[::-1]
    for y, c in zip(ypos, CLASSES):
        vals = {}
        for space in SPACES:
            on = SH[(SH.space == space) & (SH.target == "ON") & (SH["class"] == c)]
            nb = SH[(SH.space == space) & (SH.target == "NB") & (SH["class"] == c)]
            dy = 0.13 if space == "AlphaEarth" else -0.13
            v = float(on[col].iloc[0]); vals[space] = v
            ax.plot(v, y + dy, "o", ms=5.5, mfc=SPACE_COLOR[space], mec="white", mew=0.5, zorder=4)
            if len(nb):
                ax.plot(float(nb[col].iloc[0]), y + dy, "o", ms=4.6, mfc="white", mec=SPACE_COLOR[space], mew=0.9, zorder=3)
            if ref_col is not None:
                ax.plot([float(on[ref_col].iloc[0])] * 2, [y + dy - 0.11, y + dy + 0.11], color=SPACE_COLOR[space], lw=1.3, zorder=3)
        ax.plot([vals["Sentinel-2"], vals["AlphaEarth"]], [y - 0.13, y + 0.13], color="#B5B5B5", lw=0.6, zorder=2)
    ax.set_yticks(ypos); ax.set_yticklabels([CLASS_SHORT[c] for c in CLASSES])
    ax.set_ylim(-0.6, len(CLASSES) - 0.4)
    if xlim: ax.set_xlim(*xlim)
    ax.grid(axis="x", color="#E0E0E0", lw=0.4, zorder=0)
    ax.set_title(title, loc="left", fontsize=ps.TEXT_PT, fontweight="bold", pad=7)

ax_e = fig.add_subplot(bot[0, 0])
dumbbell(ax_e, "rel_shift", f"({next(labels)}) Regional Offset of Each Class\n "   # blank 2nd line: tops of (e) and (f) titles align
        , xlim=(0, 2.0))
ax_e.set_xticks([0, 0.5, 1.0, 1.5, 2.0]); ax_e.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0"])
ax_f = fig.add_subplot(bot[0, 1])
dumbbell(ax_f, "nc_recall", f"({next(labels)}) Pixels Assigned to the Correct\nClass by the Nearest PEI Centroid",
         ref_col="nc_recall_pei", xlim=(0, 1.0))

h = [Line2D([], [], marker="o", ls="none", ms=5.5, mfc=SPACE_COLOR["Sentinel-2"], mec="white", label="Sentinel-2, Ontario"),
     Line2D([], [], marker="o", ls="none", ms=5.5, mfc=SPACE_COLOR["AlphaEarth"], mec="white", label="AlphaEarth, Ontario"),
     Line2D([], [], marker="o", ls="none", ms=4.6, mfc="white", mec="#555555", mew=0.9, label="New Brunswick"),
     Line2D([], [], marker="|", ls="none", ms=7, mew=1.3, color="#555555", label="Same measure on PEI (f)")]
hc = [Line2D([], [], marker="o", ls="none", ms=5.5, mfc=ps.CLASS_COLOR[c], mec="none", label=ps.CLASS_LABEL[c])
      for c in CLASSES]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5 * (L + R), 0.0), handletextpad=0.3,
           columnspacing=1.6, frameon=False)
fig.legend(handles=hc, loc="center", ncol=5, bbox_to_anchor=(0.5 * (L + R), TOP_B - 0.085),
           handletextpad=0.25, columnspacing=1.6, frameon=False)

stem = "Fig11_domain_shift"
ps.save(fig, HERE / "out", stem)
SH.to_csv(HERE / "out" / f"{stem}_plotted_values.csv", index=False)
print("saved", stem)
