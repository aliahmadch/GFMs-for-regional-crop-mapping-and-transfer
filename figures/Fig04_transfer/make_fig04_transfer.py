"""Fig. 4, cross-regional transfer of the twelve models (Macro F1 with bootstrap intervals).

Inputs: results/ (read through figures/_style). Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v3_10pt as ps   # 10 pt standard, 6 Dec 2026 
ps.standard()                                   # one text size + one legend size, Title Case bold (4 Dec 2026)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

# ---------------- CONFIG ----------------
VERSION = "v6_10pt"
REGIONS = [("PEI test windows", "PEI test", "PEI points (held-out east)", "(a) PEI\n(in-domain)"),
           ("NB windows", "NB", "NB points", "(b) New\nBrunswick"),
           ("ON windows", "ON", "ON points", "(c) Ontario")]
XLIM = (0.30, 1.00)
DY = 0.17                                  # vertical offset: windows (+) vs field points (-)
BASELINE = "S2 + RF"                       # dashed reference line in each panel
FIG_H_MM = 134
LEG_Y_MM = 3.0                             # space under the legend
# ----------------------------------------

S = ps.summary()
rows = ps.MODELS
n = len(rows)
ypos = list(range(n))[::-1]                  # top row = first model

fig = plt.figure(figsize=(ps.WIDTH["double"], FIG_H_MM * ps.MM))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.72], wspace=0.22, left=0.415, right=0.985, top=1 - 14.0 / FIG_H_MM, bottom=32.0 / FIG_H_MM)
axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
plotted = []

def tier_bands(ax):
    prev, start = None, 0
    for i, (_, _, t) in enumerate(rows + [(None, None, None)]):
        if t != prev and prev is not None:
            y0, y1 = ypos[i - 1] - 0.5, ypos[start] + 0.5
            if list(ps.TIER_COLOR).index(prev) % 2 == 0:
                ax.axhspan(y0, y1, color="#F3F4F6", zorder=0, lw=0)
            start = i
        prev = t

for k, (title, cond, pts, lab) in enumerate(REGIONS):
    ax = axes[k]
    tier_bands(ax)
    base = ps.value(S, BASELINE, cond)[0]
    ax.axvline(base, color="#E69F00", ls=(0, (3, 2)), lw=0.7, zorder=1)
    best = max(ps.value(S, m, cond)[0] for m, _, _ in rows)
    for y, (m, name, t) in zip(ypos, rows):
        c = ps.TIER_COLOR[t]
        mu, lo, hi, err = ps.value(S, m, cond)
        yw, yp = y + DY, y - DY                       # windows above, field points below
        ax.plot([lo, hi], [yw, yw], color=c, lw=1.1, zorder=3, solid_capstyle="butt")
        ax.plot(mu, yw, "o", ms=4.6, mfc=c, mec="white", mew=0.5, zorder=4)
        pm, plo, phi, perr = ps.value(S, m, pts)
        ax.plot([plo, phi], [yp, yp], color=c, lw=0.7, alpha=0.55, zorder=3, solid_capstyle="butt")
        ax.plot(pm, yp, "D", ms=3.6, mfc="white", mec=c, mew=0.9, zorder=5)
        if abs(mu - best) < 1e-12:
            right = hi < 0.86                                   # near the panel edge: label goes left of the CI
            ax.annotate(f"{mu:.3f}", (hi if right else lo, yw), xytext=(2.5 if right else -2.5, 0), textcoords="offset points",
                        ha="left" if right else "right", va="center",
                        fontsize=ps.FS["tiny"], fontweight="bold", color=c, zorder=6,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
        plotted.append([m, cond, mu, lo, hi, pts, pm, plo, phi])
    ax.set_xlim(*XLIM); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.set_xticklabels(["0.4", "0.6", "0.8", "1.0"]); ax.set_xticks([0.3, 0.5, 0.7, 0.9], minor=True)
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.grid(axis="x", color="#D9D9D9", lw=0.4, zorder=0)
    ax.set_title(lab, loc="left", fontsize=ps.FS["title"], fontweight="bold", pad=8)
    ax.set_xlabel("Macro F1")
    ax.set_yticks(ypos)
    if k == 0:
        ax.set_yticklabels([name for _, name, _ in rows])
        for tl, (_, _, t) in zip(ax.get_yticklabels(), rows):
            tl.set_color("#222222")
    else:
        ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(k == 0)

# (d) drop PEI -> ON
ax = axes[3]; tier_bands(ax)
for y, (m, name, t) in zip(ypos, rows):
    d = ps.value(S, m, "PEI test")[0] - ps.value(S, m, "ON")[0]
    ax.barh(y, d, height=0.62, color=ps.TIER_COLOR[t], alpha=0.9, zorder=3, lw=0)
    ax.text(d + 0.012, y, f"{d:.3f}", va="center", fontsize=ps.FS["tiny"], color="#333333")
    plotted.append([m, "drop PEI->ON", d, None, None, None, None, None, None])
ax.set_xlim(0, 0.36); ax.set_ylim(-0.6, n - 0.4); ax.set_xticks([0.1, 0.3]); ax.set_xticks([0.2], minor=True)
ax.set_yticks(ypos); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.grid(axis="x", color="#D9D9D9", lw=0.4, zorder=0)
ax.set_title("(d) PEI to ON\ndrop", loc="left", fontsize=ps.FS["title"], fontweight="bold", pad=8)
ax.set_xlabel("Δ Macro F1")

# tier brackets left of the model names
axl = axes[0]
trans = axl.get_yaxis_transform()
fig.canvas.draw(); _R = fig.canvas.get_renderer()
_namew = max(t.get_window_extent(_R).width for t in axl.get_yticklabels()) / fig.dpi * 25.4      # mm
_axw = axl.get_position().width * ps.WIDTH["double"] * 25.4                                     # mm
X_BRACKET = -(_namew + 2.6) / _axw
i = 0
while i < n:
    t = rows[i][2]; j = i
    while j + 1 < n and rows[j + 1][2] == t: j += 1
    y_top, y_bot = ypos[i] + 0.38, ypos[j] - 0.38
    x = X_BRACKET
    axl.plot([x, x], [y_bot, y_top], transform=trans, color=ps.TIER_COLOR[t], lw=1.6, clip_on=False, solid_capstyle="butt")
    axl.text(x - 1.4 / _axw, (y_top + y_bot) / 2, ps.TIER_LABEL[t], transform=trans, ha="right", va="center",
             fontsize=ps.FS["small"], color=ps.TIER_COLOR[t], fontweight="bold", linespacing=0.95)
    i = j + 1

err_txt = ps.value(S, rows[0][0], "ON")[3]
handles = [Line2D([], [], marker="o", ls="-", color="#444444", mfc="#444444", mec="white", ms=4.6, lw=1.1,
                  label=f"Test windows, mean ({err_txt})"),
           Line2D([], [], marker="D", ls="-", lw=0.7, color="#9A9A9A", mfc="white", mec="#444444", ms=3.6, mew=0.9,
                  label="AAFC field points (95% bootstrap CI; PEI: held-out east)"),
           Line2D([], [], color="#E69F00", ls=(0, (3, 2)), lw=0.7, label="S2 + RF baseline (windows)")]
fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.55, LEG_Y_MM / FIG_H_MM), borderaxespad=0.0, handlelength=2.2, columnspacing=2.4)
fig.add_artist(Line2D([0.5, 0.5], [0.0, 0.002], alpha=0, transform=fig.transFigure))   # keeps a margin below the legend

stem = "Fig04_transfer"
ps.save(fig, HERE / "out", stem)
pd.DataFrame(plotted, columns=["model", "condition", "value", "low", "high", "points_condition", "points_value", "points_low", "points_high"]).to_csv(
    HERE / "out" / f"{stem}_plotted_values.csv", index=False)
print("saved", stem, "| protocol", ps.protocol())
