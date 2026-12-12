"""Fig. S1, spread of Macro F1 across the three seeds.

Inputs: results/results_runs.csv. Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v3_10pt as ps
ps.standard()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

VERSION = "v5_10pt"
COLS = [("PEI test", "PEI Test Windows"), ("NB", "NB Windows"), ("ON", "ON Windows"),
        ("PEI points (held-out east)", "PEI Field Points"), ("NB points", "NB Field Points"), ("ON points", "ON Field Points")]
METRIC = "Macro F1 (present)"
XL = 0.075

R = pd.read_csv(ps.DATA / "results_runs.csv")
models = [m for m, _, _ in ps.MODELS]; tiers = [t for _, _, t in ps.MODELS]
ypos, y = [], 0.0
for i, t in enumerate(tiers):
    if i and t != tiers[i - 1]: y += 0.6
    ypos.append(y); y += 1.0
ypos = np.array(ypos)

fig = plt.figure(figsize=(186 * ps.MM, 150 * ps.MM))       # v5: 186 so the saved file stays inside 190 mm at 10 pt
gs = fig.add_gridspec(2, 3, wspace=0.14, hspace=0.30, left=0.205, right=0.99, top=0.95, bottom=0.075)
out = []
for k, (cond, title) in enumerate(COLS):
    ax = fig.add_subplot(gs[k // 3, k % 3])
    ax.axvline(0, color="#8C8C8C", lw=0.6, zorder=1)
    for yy, m, t in zip(ypos, models, tiers):
        v = R[(R["Model short"] == m) & (R["Condition short"] == cond)].sort_values("Seed")[METRIC].to_numpy()
        assert len(v) == 3, (m, cond)
        d = v - v.mean(); c = ps.TIER_COLOR[t]
        ax.plot([d.min(), d.max()], [yy, yy], color=c, lw=3.2, alpha=0.30, solid_capstyle="round", zorder=2)
        ax.plot(d, [yy] * 3, "o", ms=3.6, mfc=c, mec="white", mew=0.4, zorder=3)
        out.append([m, cond, *v, v.mean(), v.std(ddof=1), d.max() - d.min()])
    ax.set_xlim(-XL, XL); ax.set_xticks([-0.06, -0.03, 0, 0.03, 0.06])
    ax.set_xticklabels(["−0.06", "", "0", "", "0.06"])   # v5: at 10 pt the five labels touched; grid lines unchanged
    ax.set_ylim(ypos[-1] + 0.7, -0.7)
    ax.grid(axis="x", color="#E6E6E6", lw=0.4, zorder=0)
    ax.set_yticks(ypos)
    if k % 3 == 0:
        ax.set_yticklabels([n for _, n, _ in ps.MODELS])
        trans = ax.get_yaxis_transform(); i = 0
        while i < len(models):
            j = i
            while j + 1 < len(models) and tiers[j + 1] == tiers[i]: j += 1
            ax.plot([-0.012, -0.012], [ypos[i] - 0.38, ypos[j] + 0.38], transform=trans, color=ps.TIER_COLOR[tiers[i]],
                    lw=2.2, clip_on=False, solid_capstyle="butt")
            i = j + 1
        ax.tick_params(axis="y", length=0, pad=6)
    else:
        ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ps.panel_title(ax, "abcdef"[k], title, pad=8)
    if k // 3 == 1:
        bottom_axes = globals().setdefault("bottom_axes", []); bottom_axes.append(ax)


def one_x_title(fig, axes, text, gap_mm=2.6):
    """v5/v6: write a shared x-axis title once, centred on the given panels, gap_mm below their lowest tick label."""
    fig.canvas.draw(); R = fig.canvas.get_renderer(); k = 25.4 / fig.dpi; H = fig.get_figheight() * 25.4
    bot = max(H - t.get_window_extent(R).y0 * k for a in axes for t in a.get_xticklabels() if t.get_text())
    l = min(a.get_position().x0 for a in axes); r = max(a.get_position().x1 for a in axes)
    return fig.text((l + r) / 2, 1 - (bot + gap_mm) / H, text, ha="center", va="top", fontsize=ps.TEXT_PT, fontweight="bold")
one_x_title(fig, bottom_axes, "Seed Minus Three-seed Mean")
stem = "FigS1_seed_spread"
ps.save(fig, HERE / "out", stem)
pd.DataFrame(out, columns=["model", "condition", "seed42", "seed43", "seed44", "mean", "sd", "range"]).to_csv(
    HERE / "out" / f"{stem}_plotted_values.csv", index=False)
print("saved", stem, "| max range", round(max(r[-1] for r in out), 3), "| protocol", ps.protocol())
