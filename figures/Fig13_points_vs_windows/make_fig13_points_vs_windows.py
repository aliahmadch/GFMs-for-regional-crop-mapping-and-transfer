"""Fig. 13, accuracy at field-survey points against accuracy in the test windows.

Inputs: results/ (read through figures/_style). Output: out/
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
VERSION = "v5_10pt"
PANELS = [("PEI test", "PEI points (held-out east)", "(a) PEI"),
          ("NB", "NB points", "(b) New Brunswick"),
          ("ON", "ON points", "(c) Ontario")]
PAD = 0.03                                   # axis padding around the data (Macro F1 units)
MS = 5.5                                     # marker size
FS = ps.TEXT_PT
# geometry (mm, measured from the top)
W_MM = 188.0
S_MM = 48.0                                  # side of each square panel
X_AX = [19.0, 82.0, 145.0]                   # left edge of each panel
LEG_TOP = 1.0                                # legend at the top
AX_TOP = 33.0                                # top of the three panels
TITLE_GAP = 3.0                              # panel title bottom -> panel top (same for a, b, c)
H_MM = 100.0
# ----------------------------------------

S = ps.summary()
models = [m for m, _, _ in ps.MODELS]
def row(m, c):
    r = S[(S["Model short"] == m) & (S["Condition short"] == c)].iloc[0]
    return r["Macro F1 (present) mean"], r["F1 CI low mean"], r["F1 CI high mean"]

fig = plt.figure(figsize=(W_MM * ps.MM, H_MM * ps.MM))
def ax_mm(x, y, w, h): return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
def ftext(x, y, s, **k):
    k.setdefault("fontsize", FS); return fig.text(x / W_MM, 1 - y / H_MM, s, **k)
fig.canvas.draw(); R = fig.canvas.get_renderer()
def ext(a):
    b = a.get_window_extent(R); k = 25.4 / fig.dpi
    return b.x0 * k, H_MM - b.y1 * k, b.x1 * k, H_MM - b.y0 * k        # left, top, right, bottom (mm, y down)

plotted, axes = [], []
for k, (wc, pc, title) in enumerate(PANELS):
    ax = ax_mm(X_AX[k], AX_TOP, S_MM, S_MM); axes.append(ax)
    X = {m: row(m, wc) for m in models}; Y = {m: row(m, pc) for m in models}
    lo = min(min(v[1] for v in X.values()), min(v[1] for v in Y.values())) - PAD
    hi = max(max(v[2] for v in X.values()), max(v[2] for v in Y.values())) + PAD
    lo, hi = np.floor(lo * 20) / 20, min(1.0, np.ceil(hi * 20) / 20)
    ax.plot([lo, hi], [lo, hi], color="#8C8C8C", ls=(0, (3, 2)), lw=0.7, zorder=1)
    t11 = hi - 0.07 * (hi - lo)
    ax.text(t11, t11 - 0.035 * (hi - lo), "1:1", ha="left", va="top", fontsize=FS, color="#6B6B6B",
            rotation=45, rotation_mode="anchor")
    for m in models[::-1]:                       # AlphaEarth drawn last = on top
        c = ps.TIER_COLOR[ps.tier_of(m)]
        (x, xl, xh), (y, yl, yh) = X[m], Y[m]
        ax.plot([xl, xh], [y, y], color=c, lw=0.5, alpha=0.6, zorder=2, solid_capstyle="butt")
        ax.plot([x, x], [yl, yh], color=c, lw=0.5, alpha=0.6, zorder=2, solid_capstyle="butt")
        ax.plot(x, y, ps.MODEL_MARKER[m], ms=MS, mfc=c, mec="white", mew=0.5, zorder=3)
        plotted.append([title, m, wc, x, xl, xh, pc, y, yl, yh])
    rho = pd.Series([X[m][0] for m in models]).rank().corr(pd.Series([Y[m][0] for m in models]).rank())  # Spearman
    ax.text(0.96, 0.04, f"ρ = {rho:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS, color="#333333")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ticks = np.round(np.arange(np.ceil(lo * 10) / 10, hi + 1e-9, 0.1), 1)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks]); ax.set_yticklabels([f"{t:.1f}" for t in ticks])
    ax.tick_params(labelsize=FS)
    ax.grid(color="#E6E6E6", lw=0.4, zorder=0)
    print(title, "rho", round(rho, 4))

fig.canvas.draw()
# panel titles: same gap above the top of each panel's drawn content (top tick label or axes frame)
for k, (_, _, title) in enumerate(PANELS):
    ax = axes[k]; top = min([AX_TOP] + [ext(t)[1] for t in ax.get_yticklabels() if t.get_text()])
    ftext(ext(ax)[0] if False else X_AX[k] - 0.0, top - TITLE_GAP, title, ha="left", va="bottom", fontweight="bold")
# one y title at the left, centred on the panels; one x title under the figure, centred on the panels
ytl = min(ext(t)[0] for t in axes[0].get_yticklabels() if t.get_text())
xtb = max(ext(t)[3] for ax in axes for t in ax.get_xticklabels() if t.get_text())
G = 2.6                                                        # tick labels -> axis title, same on both axes
yt = ftext(0, AX_TOP + S_MM / 2, "Field Points", rotation=90, ha="right", va="center", fontweight="bold")
yt.set_x((ytl - G) / W_MM)
xt = ftext((X_AX[0] + X_AX[-1] + S_MM) / 2, xtb + G, "Test Windows", ha="center", va="top", fontweight="bold")

# legend: 12 models, 3 columns x 4 rows in model order (column-first)
handles = [Line2D([], [], marker=ps.MODEL_MARKER[m], ls="none", ms=MS, mfc=ps.TIER_COLOR[t], mec="white", mew=0.5,
                  label=n) for m, n, t in ps.MODELS]
cx = (X_AX[0] + X_AX[-1] + S_MM) / 2
leg = fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(cx / W_MM, 1 - LEG_TOP / H_MM),
                 handletextpad=0.3, columnspacing=2.4, fontsize=FS, labelspacing=0.45, borderaxespad=0)
fig.canvas.draw()
print(f"legend {ext(leg)[1]:.1f}-{ext(leg)[3]:.1f} mm | titles at {AX_TOP - TITLE_GAP:.1f} | x title bottom {ext(xt)[3]:.1f} of {H_MM}"
      f" | y title left {ext(yt)[0]:.1f}")

stem = "Fig13_points_vs_windows"
ps.save(fig, HERE / "out", stem)
pd.DataFrame(plotted, columns=["panel", "model", "window_condition", "window_f1", "window_ci_low", "window_ci_high",
                               "points_condition", "points_f1", "points_ci_low", "points_ci_high"]).to_csv(
    HERE / "out" / f"{stem}_plotted_values.csv", index=False)
print("saved", stem, "| protocol", ps.protocol())
