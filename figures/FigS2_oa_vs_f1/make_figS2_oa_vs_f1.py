"""Fig. S2, overall accuracy against Macro F1.

Inputs: results/ (read through figures/_style). Output: out/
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
VERSION = "v5_10pt"
PANELS = [("NB", "(a) New Brunswick Windows"), ("ON", "(b) Ontario Windows")]
XLIM = (0.30, 1.00)
# ----------------------------------------

S = ps.summary()
rows = ps.MODELS; n = len(rows); ypos = np.arange(n)[::-1]
def get(m, c, col):
    r = S[(S["Model short"] == m) & (S["Condition short"] == c)]
    assert len(r) == 1, (m, c)
    return float(r[col + " mean"].iloc[0])

fig = plt.figure(figsize=(ps.WIDTH["double"], 100 * ps.MM))
gs = fig.add_gridspec(1, 2, wspace=0.34, left=0.235, right=0.915, top=0.85, bottom=0.12)
out = []
for k, (cond, title) in enumerate(PANELS):
    ax = fig.add_subplot(gs[0, k])
    for y, (m, name, t) in zip(ypos, rows):
        c = ps.TIER_COLOR[t]
        oa, f1 = get(m, cond, "Overall accuracy"), get(m, cond, "Macro F1 (present)")
        ax.plot([f1, oa], [y, y], color=c, lw=1.0, alpha=0.55, zorder=2, solid_capstyle="butt")
        ax.plot(f1, y, "o", ms=5.0, mfc=c, mec="white", mew=0.5, zorder=4)
        ax.plot(oa, y, "s", ms=4.8, mfc="white", mec=c, mew=0.9, zorder=4)
        ax.text(1.03, y, f"{oa - f1:+.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=ps.FS["small"], color="#333333")
        out.append([m, cond, oa, f1, oa - f1])
    # tier bands
    prev, start = None, 0
    for i, (_, _, t) in enumerate(rows + [(None, None, None)]):
        if t != prev and prev is not None:
            if list(ps.TIER_COLOR).index(prev) % 2 == 0:
                ax.axhspan(ypos[i - 1] - 0.5, ypos[start] + 0.5, color="#F3F4F6", zorder=0, lw=0)
            start = i
        prev = t
    ax.set_xlim(*XLIM); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.set_xticks([0.3, 0.5, 0.7, 0.9], minor=True)
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.grid(axis="x", color="#D9D9D9", lw=0.4, zorder=0)
    axes_all = globals().setdefault("axes_all", []); axes_all.append(ax)
    ax.set_title(title, loc="left", fontsize=ps.FS["title"], fontweight="bold", pad=8)
    ax.set_yticks(ypos)
    if k == 0:
        ax.set_yticklabels([nm for _, nm, _ in rows]); ax.tick_params(axis="y", length=0, pad=7)
        trans = ax.get_yaxis_transform(); i = 0
        while i < n:
            t = rows[i][2]; j = i
            while j + 1 < n and rows[j + 1][2] == t: j += 1
            ax.plot([-0.014, -0.014], [ypos[j] - 0.38, ypos[i] + 0.38], transform=trans, color=ps.TIER_COLOR[t], lw=2.0,
                    clip_on=False, solid_capstyle="butt")
            i = j + 1
    else:
        ax.set_yticklabels([]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_title(f"{title}", loc="left", fontsize=ps.FS["title"], fontweight="bold", pad=8)
    ax.text(1.03, 1.0, "OA-\nMacro F1", transform=ax.transAxes, ha="left", va="bottom", fontsize=ps.FS["small"],
            fontweight="bold", linespacing=1.0)

h = [Line2D([], [], marker="o", ls="none", ms=5.0, mfc="#444444", mec="white", label="Macro F1 (present classes)"),
     Line2D([], [], marker="s", ls="none", ms=4.8, mfc="white", mec="#444444", mew=0.9, label="Overall accuracy (OA)")]
fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.59, 1.0), columnspacing=2.4, handletextpad=0.4)


def one_x_title(fig, axes, text, gap_mm=2.6):
    """v5/v6: write a shared x-axis title once, centred on the given panels, gap_mm below their lowest tick label."""
    fig.canvas.draw(); R = fig.canvas.get_renderer(); k = 25.4 / fig.dpi; H = fig.get_figheight() * 25.4
    bot = max(H - t.get_window_extent(R).y0 * k for a in axes for t in a.get_xticklabels() if t.get_text())
    l = min(a.get_position().x0 for a in axes); r = max(a.get_position().x1 for a in axes)
    return fig.text((l + r) / 2, 1 - (bot + gap_mm) / H, text, ha="center", va="top", fontsize=ps.TEXT_PT, fontweight="bold")
one_x_title(fig, axes_all, "Score")
stem = "FigS2_oa_vs_f1"
ps.save(fig, HERE / "out", stem)
pd.DataFrame(out, columns=["model", "condition", "OA", "Macro F1", "gap"]).to_csv(HERE / "out" / f"{stem}_plotted_values.csv", index=False)
print("saved", stem, "| protocol", ps.protocol())
