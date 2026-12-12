"""Fig. 10, class-level difference between AlphaEarth and Sentinel-2 models, and per-class F1.

Inputs: data/fig7_v2_stats.npz (fig7_prepare_v2.py). Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v2 as ps
ps.standard()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable

VERSION = "v6"
FS = ps.TEXT_PT
TXT, GREY = "#1A1A1A", "#6B6B6B"
C_OK = LinearSegmentedColormap.from_list("ok", ["#FFFFFF", "#DCE4EA", "#9FB3C3", "#5B7891", "#2E4A62", "#16283A"])
C_DIF = LinearSegmentedColormap.from_list("dif", ["#9A5B00", "#E69F00", "#F6DDA6", "#FFFFFF", "#BCC8E6", "#5D74B8", "#1F3A93"])
WRAP = {"Potatoes": "Potatoes", "Pasture and Forages": "Pasture and\nforages", "Barley": "Barley",
        "Corn for Grain": "Corn for\ngrain", "Wheat": "Wheat"}

D = np.load(HERE / "data" / "fig7_v2_stats.npz", allow_pickle=False)
models, classes = list(D["models"]), list(D["classes"])
K = len(classes)
share_pix = D["support"] / D["support"].sum()

# ---------------- geometry (mm, top-down) ----------------
W_MM, H_MM = 189, 203                # v6: 189 so the saved file (0.5 mm pad each side) is 190 mm; 203 = height used, no blank strip at the bottom
CW, CEH = 18.0, 11.0                 # class column width (both panels); row height of (a)
X0 = 46.0                            # left edge of the class columns in (a) and (b)
TA = 13.5                            # top of (a) cells
CH, TG = 6.0, 2.2                    # row height and tier gap in (b)
MW, MGAP = 18.0, 1.6                 # macro F1 column in (b)
CB_GAP = 9.0                         # v6: (a) right edge -> colour bar (was 6.0)
TITLE_GAP = 3.0                      # v6: panel title bottom -> top of its panel content
HEAD_GAP = 3.0                       # v6: bottom of column names -> first row of (b) (was 1.4)
SQ_GAP = 1.2                         # v6: colour square bottom -> top of crop name (was ~6 above 2-line names)

fig = plt.figure(figsize=(W_MM * ps.MM, H_MM * ps.MM))
fig.canvas.draw(); R = fig.canvas.get_renderer()
def ext(t): 
    b = t.get_window_extent(R); k = 25.4 / fig.dpi
    return b.x0 * k, H_MM - b.y1 * k, b.x1 * k, H_MM - b.y0 * k     # left, top, right, bottom in mm (y down)
def width_mm(t): return t.get_window_extent(R).width / fig.dpi * 25.4
def lum(rgba): return 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
cv = fig.add_axes([0, 0, 1, 1]); cv.set_axis_off(); cv.set_xlim(0, W_MM); cv.set_ylim(H_MM, 0)   # mm canvas, y down
def T(x, y, s, **k):
    k.setdefault("fontsize", FS); k.setdefault("color", TXT)
    return cv.text(x, y, s, **k)
def box(x, y, w, h, **k): cv.add_patch(Rectangle((x, y), w, h, **k))

# ---------------- (a) paired difference matrix ----------------
dif, sig = D["diff"], D["diff_sig"]
ben = np.where(np.eye(K, dtype=bool), dif, -dif)                   # >0 = AlphaEarth better
nd = Normalize(-40, 40)
for r in range(K):
    for c in range(K):
        col = C_DIF(nd(ben[r, c])); x, y = X0 + c * CW, TA + r * CEH
        box(x, y, CW, CEH, fc=col, ec="white", lw=0.8)
        s = f"{dif[r, c]:+.0f}" if abs(dif[r, c]) >= 0.5 else "0"
        T(x + CW / 2, y + CEH / 2, s.replace("-", "−"), ha="center", va="center",
          color=("white" if lum(col) < 0.55 else TXT) if sig[r, c] else "#9A9A9A",
          fontweight="bold" if r == c else "normal", style="normal" if sig[r, c] else "italic")
box(X0, TA, 5 * CW, 5 * CEH, fill=False, ec="#9A9A9A", lw=0.5)
for r in range(K): box(X0 + r * CW, TA + r * CEH, CW, CEH, fill=False, ec=TXT, lw=0.8, zorder=4)
ylab_left = []
for r, c in enumerate(classes):
    yc = TA + (r + 0.5) * CEH
    t1 = T(X0 - 1.8, yc - 1.9, ps.CLASS_LABEL[c], ha="right", va="center")
    t2 = T(X0 - 1.8, yc + 2.1, f"{100 * share_pix[r]:.0f}% of pixels" if r == 0 else f"{100 * share_pix[r]:.0f}%",
           ha="right", va="center", color=GREY)
    ylab_left += [ext(t1)[0], ext(t2)[0]]
yb = TA + 5 * CEH + 1.6
xt_bottom = []
for c, cl in enumerate(classes):
    xt_bottom.append(ext(T(X0 + (c + 0.5) * CW, yb, WRAP[cl], ha="center", va="top", linespacing=1.0))[3])
xtitle = T(X0 + 2.5 * CW, yb + 11.0, "Predicted Class", ha="center", va="top", fontweight="bold")
GAP_X = ext(xtitle)[1] - max(xt_bottom)                  # x tick names -> x title (unchanged from v5)
ytitle = T(0, TA + 2.5 * CEH, "Reference Class (ACI)", rotation=90, ha="right", va="center", fontweight="bold")
ytitle.set_x(min(ylab_left) - GAP_X)                     # v6: same gap on the left
YT_LEFT = ext(ytitle)[0]
xv = X0 + 5 * CW + CB_GAP
va_ = fig.add_axes([xv / W_MM, 1 - (TA + 5 * CEH) / H_MM, 1.8 / W_MM, 5 * CEH / H_MM])
cb = fig.colorbar(ScalarMappable(norm=nd, cmap=C_DIF), cax=va_, orientation="vertical")
cb.set_ticks([-40, -20, 0, 20, 40]); cb.set_ticklabels(["40", "20", "0", "20", "40"])
cb.ax.tick_params(labelsize=FS, length=1.8, width=0.5, pad=1.2); cb.outline.set_linewidth(0.5)
cb.set_label("Percentage Points", fontsize=FS, fontweight="bold", labelpad=3)
T(xv + 0.9, TA - 3.2, "AlphaEarth\nbetter", ha="center", va="bottom", color="#1F3A93", linespacing=1.0)
T(xv + 0.9, TA + 5 * CEH + 3.4, "XGBoost (S2)\nbetter", ha="center", va="top", color="#9A5B00", linespacing=1.0)
TX = YT_LEFT                                             # left edge of both panel titles
T(TX, TA - TITLE_GAP, "(a) AlphaEarth + XGBoost Minus XGBoost (S2)", ha="left", va="bottom", fontweight="bold")
A_BOTTOM = ext(xtitle)[3]

# ---------------- (b) per-class F1, all models ----------------
f1, tie, macro = D["f1"], D["tie"], D["macro"]
xc0 = X0; xm = xc0 + 5 * CW + MGAP
XS = 1.2; x_bar = xc0 - 1.0 - XS; XN = x_bar - 1.2
TB = A_BOTTOM + 10.0                                     # (b) title baseline area (v5 gap (a) -> (b) key was ~9 mm)
tb = T(TX, TB, "(b) Per-class F1 of All 12 Models in Ontario", ha="left", va="top", fontweight="bold")
SQ_TOP = ext(tb)[3] + TITLE_GAP                          # colour squares just under the title gap
HT = SQ_TOP + 2.4 + SQ_GAP                               # top line of all column names
heads = []
for k, c in enumerate(classes + ["Macro F1"]):
    xx = xc0 + (k + 0.5) * CW if k < K else xm + MW / 2
    heads.append(T(xx, HT, WRAP[c] if k < K else "Macro\nF1", ha="center", va="top", linespacing=1.0))
    if k < K:
        box(xx - 1.2, SQ_TOP, 2.4, 2.4, fc=ps.CLASS_COLOR[c], ec="none")
TF = max(ext(h)[3] for h in heads) + HEAD_GAP            # top of the first row
tiers = [t for _, _, t in ps.MODELS]
ys, y = [], TF
for i, t in enumerate(tiers):
    if i and t != tiers[i - 1]: y += TG
    ys.append(y); y += CH
nf = Normalize(0, 1)
rows = []; name_left = []
for i, m in enumerate(models):
    y0 = ys[i]; t = ps.tier_of(m)
    box(x_bar, y0 + 0.3, XS, CH - 0.6, fc=ps.TIER_COLOR[t], ec="none")
    name_left.append(ext(T(XN, y0 + CH / 2, ps.display(m), ha="right", va="center"))[0])
    vals = list(f1[i]) + [macro[i]]
    for k, v in enumerate(vals):
        xx = xc0 + k * CW if k < K else xm; ww = CW if k < K else MW
        col = C_OK(nf(v))
        box(xx, y0, ww, CH, fc=col, ec="white", lw=0.8)
        best = v >= max(f1[:, k]) - 1e-12 if k < K else v >= macro.max() - 1e-12
        T(xx + ww / 2, y0 + CH / 2, f"{v:.3f}", ha="center", va="center",
          color="white" if lum(col) < 0.55 else TXT, fontweight="bold" if best else "normal")
        if tie[i, k]:
            box(xx + 0.5, y0 + 0.45, ww - 1.0, CH - 0.9, fill=False, ec=TXT, lw=0.9, zorder=4)
    rows.append([ps.display(m), t] + [round(v, 4) for v in vals] + [bool(b) for b in tie[i]])
B_BOTTOM = ys[-1] + CH
# tier key below (b), centred under the panel (model names to Macro F1 column)
KY = B_BOTTOM + 6.0
items = []
for t in ["AlphaEarth", "Foundation (S2)", "Deep learning (S2)", "Classical (S2)", "Control"]:
    tx = T(0, KY, ps.TIER_LABEL[t].replace("\n", " "), va="center"); items.append((t, tx, width_mm(tx)))
total = sum(2.4 + w + 4.0 for _, _, w in items) - 4.0
kx = (min(name_left) + xm + MW) / 2 - total / 2
for t, tx, w in items:
    box(kx, KY - 1.4, 1.4, 2.8, fc=ps.TIER_COLOR[t], ec="none")
    tx.set_x(kx + 2.4); kx += 2.4 + w + 4.0
H_USED = KY + 3.0
print(f"gap x {GAP_X:.2f} mm | y title right edge -> names {min(ylab_left) - ext(ytitle)[2]:.2f} mm | "
      f"(a) bottom {A_BOTTOM:.1f} | (b) rows {TF:.1f}-{B_BOTTOM:.1f} | key at {KY:.1f} | used {H_USED:.1f} of {H_MM} mm")

stem = "Fig10_class_difference_and_f1"
ps.save(fig, HERE / "out", stem)
pd.DataFrame([[classes[r], classes[c], dif[r, c], D["diff_lo"][r, c], D["diff_hi"][r, c], bool(sig[r, c])]
              for r in range(K) for c in range(K)],
             columns=["reference", "predicted", "diff_pp", "ci_low", "ci_high", "ci_excludes_0"]
             ).to_csv(HERE / "out" / f"{stem}_a_difference_values.csv", index=False)
pd.DataFrame(rows, columns=["model", "tier"] + [f"f1_{c}" for c in classes] + ["macro_f1"] + [f"tie_{c}" for c in classes + ["macro"]][:tie.shape[1]]
             ).to_csv(HERE / "out" / f"{stem}_b_f1_values.csv", index=False)
print("saved", stem, "| protocol", ps.protocol())
