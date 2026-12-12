"""Fig. 9, Ontario confusion matrices for four representative models.

Inputs: data/fig7_v2_stats.npz (fig7_prepare_v2.py, reads results/). Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v3_10pt as ps
ps.standard()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable

VERSION = "v7_10pt"
CM_MODELS = ["S2 + XGBoost", "U-Net", "Prithvi (fine-tuned)", "AlphaEarth + XGBoost"]
FS = ps.TEXT_PT
TXT, GREY = "#1A1A1A", "#6B6B6B"
C_OK = LinearSegmentedColormap.from_list("ok", ["#FFFFFF", "#DCE4EA", "#9FB3C3", "#5B7891", "#2E4A62", "#16283A"])
C_BAD = LinearSegmentedColormap.from_list("bad", ["#FFFFFF", "#F9DCD6", "#EFA394", "#D8604B", "#B2182B", "#6E0F1A"])

D = np.load(HERE / "data" / "fig7_v2_stats.npz", allow_pickle=False)
models, classes = list(D["models"]), list(D["classes"])
K = len(classes); idx = {m: i for i, m in enumerate(models)}
share_pix = D["support"] / D["support"].sum()

# ---------------- geometry (mm, top-down) ----------------
W_MM = 190
CELL, GAPF, F1W = 10.8, 1.6, 11.5
BW = 5 * CELL + GAPF + F1W                       # matrix + F1 column
GAPX = 11.0
KEY_Y = 6.5                                      # top of the colour-key bars (their titles sit above)
TICK_PAD, AX_PAD, AXT_H = 1.6, 2.6, 3.6          # tick labels, "Predicted Class" (height of one 10 pt line)
KEY_GAP = 9.0                                    # colour-key tick labels -> (a, b) titles
TITLE_H, TITLE_GAP = 3.6, 2.6                    # panel title line, title -> matrix
ROW_GAP = 6.5                                    # class names of (a, b) -> titles of (c, d) (v7: closer)
H_MM = 240                                       # provisional; trimmed below

fig = plt.figure(figsize=(W_MM * ps.MM, H_MM * ps.MM))
fig.canvas.draw(); R = fig.canvas.get_renderer()
def Y(yt): return H_MM - yt
def ax_mm(x, yt_top, w, h):
    a = fig.add_axes([x / W_MM, Y(yt_top + h) / H_MM, w / W_MM, h / H_MM]); a.set_axis_off(); return a
def ftext(x, yt, s, **k):
    k.setdefault("fontsize", FS); k.setdefault("color", TXT)
    return fig.text(x / W_MM, Y(yt) / H_MM, s, **k)
def h_mm(t): return t.get_window_extent(R).height / fig.dpi * 25.4
def w_mm(t): return t.get_window_extent(R).width / fig.dpi * 25.4
def lum(rgba): return 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]

# measured once at 10 pt: rotated tick-label height and widest row label -> left margin
probe = [ftext(0, 0, ps.CLASS_LABEL[c], rotation=45) for c in classes]
TICK_H = max(h_mm(t) for t in probe); [t.remove() for t in probe]
probe = [ftext(0, 0, ps.CLASS_LABEL[c]) for c in classes] + [ftext(0, 0, "3% of pixels")]
ROWLAB_W = max(w_mm(t) for t in probe); [t.remove() for t in probe]
XL = 7.5 + 2.0 + ROWLAB_W + 1.8                  # vertical axis title, gap, row labels, gap
XC = [XL, XL + BW + GAPX]
assert XC[1] + BW <= W_MM - 1.0, f"too wide: {XC[1] + BW:.1f} mm"
KEY_BOTTOM = KEY_Y + 1.8 + 5.0                   # bar + tick labels
ROW_T = [KEY_BOTTOM + KEY_GAP + TITLE_H + TITLE_GAP]                  # matrix tops
BLOCK_H = 5 * CELL + TICK_PAD + TICK_H                               # matrix and class names (v7: axis titles written once)
ROW_T.append(ROW_T[0] + BLOCK_H + ROW_GAP + TITLE_H + TITLE_GAP)
H_NEW = ROW_T[1] + BLOCK_H + AX_PAD + AXT_H + 2.0                   # + the single "Predicted Class" line
fig.set_size_inches(W_MM * ps.MM, H_NEW * ps.MM); H_MM = H_NEW

def hbar(xc, yt, w, cmap, norm, label):
    a = fig.add_axes([(xc - w / 2) / W_MM, Y(yt + 1.8) / H_MM, w / W_MM, 1.8 / H_MM])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=a, orientation="horizontal")
    cb.set_ticks([0, 25, 50, 75, 100]); cb.ax.tick_params(labelsize=FS, length=1.8, width=0.5, pad=1.2)
    cb.outline.set_linewidth(0.5); ftext(xc, yt - 1.6, label, ha="center", va="bottom")
nok = Normalize(0, 100)
mid = (XC[0] + XC[1] + BW) / 2
hbar(mid - 36, KEY_Y, 46, C_OK, nok, "Correct, % of reference class (diagonal)")
hbar(mid + 36, KEY_Y, 46, C_BAD, nok, "Confused, % of reference class (off-diagonal)")

rows = []
for b, m in enumerate(CM_MODELS):
    x, yt = XC[b % 2], ROW_T[b // 2]
    ax = ax_mm(x, yt, BW, 5 * CELL); ax.set_xlim(0, BW); ax.set_ylim(0, 5 * CELL)
    M = D["share"][idx[m]] * 100; f1 = D["f1"][idx[m]]
    for r in range(K):
        y0 = (K - 1 - r) * CELL
        for c in range(K):
            v = M[r, c]; col = C_OK(nok(v)) if r == c else C_BAD(nok(v))
            ax.add_patch(Rectangle((c * CELL, y0), CELL, CELL, fc=col, ec="white", lw=0.8))
            ax.text((c + 0.5) * CELL, y0 + CELL / 2, f"{v:.0f}", ha="center", va="center", fontsize=FS,
                    color="white" if lum(col) < 0.55 else TXT, fontweight="bold" if r == c else "normal")
        xf = 5 * CELL + GAPF
        ax.add_patch(Rectangle((xf, y0 + 0.7), F1W, CELL - 1.4, fc="#F2F2F2", ec="none"))
        ax.add_patch(Rectangle((xf, y0 + 0.7), F1W * f1[r], CELL - 1.4, fc=ps.TIER_COLOR[ps.tier_of(m)], alpha=0.30, ec="none"))
        ax.text(xf + F1W / 2, y0 + CELL / 2, f"{f1[r]:.2f}", ha="center", va="center", fontsize=FS, color=TXT)
        rows.append([ps.display(m), classes[r]] + [round(M[r, c], 3) for c in range(K)] + [round(f1[r], 4)])
    ax.add_patch(Rectangle((0, 0), 5 * CELL, 5 * CELL, fill=False, ec="#9A9A9A", lw=0.5))
    yb = yt + 5 * CELL + TICK_PAD
    for c, cl in enumerate(classes):        # full names, rotated; text ends under the cell centre
        ftext(x + (c + 0.5) * CELL + 1.2, yb, ps.CLASS_LABEL[cl], ha="right", va="top", rotation=45,
              rotation_mode="anchor")
    ftext(x + 5 * CELL + GAPF + F1W / 2 + 1.0, yb, "F1", ha="right", va="top", rotation=45, rotation_mode="anchor",
          style="italic")
    ftext(x, yt - TITLE_GAP, f"({'abcd'[b]}) {ps.display(m)}", ha="left", va="bottom", fontweight="bold")  # top left
    if b % 2 == 0:
        for r, c in enumerate(classes):
            yc = yt + (r + 0.5) * CELL
            ftext(x - 1.8, yc - 1.9, ps.CLASS_LABEL[c], ha="right", va="center")
            ftext(x - 1.8, yc + 2.1, f"{100 * share_pix[r]:.0f}% of pixels" if r == 0 else f"{100 * share_pix[r]:.0f}%",
                  ha="right", va="center", color=GREY)
# axis titles written once (v7): reference class at the left middle of all panels, predicted class centred under (c, d)
ftext(4.2, (ROW_T[0] + ROW_T[1] + 5 * CELL) / 2, "Reference Class (ACI)", rotation=90, ha="center", va="center", fontweight="bold")
ftext((XC[0] + XC[1] + 5 * CELL) / 2, ROW_T[1] + 5 * CELL + TICK_PAD + TICK_H + AX_PAD, "Predicted Class", ha="center", va="top",
      fontweight="bold")

stem = "Fig09_confusion"
ps.save(fig, HERE / "out", stem)
pd.DataFrame(rows, columns=["model", "reference"] + [f"pred_{c}_pct" for c in classes] + ["f1"]
             ).to_csv(HERE / "out" / f"{stem}_plotted_values.csv", index=False)
print("saved", stem, f"| {W_MM} x {H_MM:.0f} mm | protocol", ps.protocol())
