"""Figs. 7 and 8, prediction maps for the New Brunswick test windows (A and B).

Inputs: data/ from fig6_maps_prepare.py. Set WIN below to choose the window. Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v3_10pt as ps
ps.standard()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib import patheffects as pe

WIN = sys.argv[1] if len(sys.argv) > 1 else "NB_B"
VERSION = "v2_10pt"
FS, TXT, GREY = ps.TEXT_PT, "#1A1A1A", "#6B6B6B"
CLASSES = ps.CLASSES
CLASS_RGB = np.array([to_rgb(ps.CLASS_COLOR[c]) for c in CLASSES])
NOT_SCORED = np.array(to_rgb("#FFFFFF"))
PALE = 0.38
ZERO = "#E2E2E2"                                                              # pasture pixel no model paints as a crop
PH = ListedColormap([ZERO] + [tuple(c) for c in plt.get_cmap("magma_r")(np.linspace(0.10, 0.92, 12))])
CELL = 10                                                                     # 300 m cells for (b, c)
DBINS = [0, 1e-9, 0.05, 0.10, 0.25, 0.50, 1.0001]
DCOL = [ZERO, "#F6C9C4", "#EC9488", "#D9584C", "#B52A2E", "#6E0F1C"]
HALO = [pe.withStroke(linewidth=3.2, foreground="white")]

D = np.load(HERE / "data" / f"fig6_maps_{WIN}.npz", allow_pickle=False)
LED = pd.read_csv(HERE / "data" / "fig6_ledger.csv")
WS = pd.read_csv(HERE / "data" / f"fig6_maps_{WIN}_window_scores.csv")
ZS = pd.read_csv(HERE / "data" / f"fig6_maps_{WIN}_zoom_scores.csv")
ref = D["ref"]; zr, zc, ZB = D["zoom_rc"]; ZM = list(D["zoom_models"])
WNAME = WIN.replace("_", " ")

def rgb_classes(a):
    out = np.empty(a.shape + (3,)); out[:] = NOT_SCORED
    for k in range(5): out[a == k] = CLASS_RGB[k]
    return out
def rgb_quiet_loud(pred, refa):
    out = np.empty(pred.shape + (3,)); out[:] = NOT_SCORED
    ok = (pred == refa) & (refa != 255); bad = (pred != refa) & (refa != 255)
    for k in range(5):
        out[ok & (refa == k)] = 1 - PALE * (1 - CLASS_RGB[k])
        out[bad & (pred == k)] = CLASS_RGB[k]
    return out
def rgb_phantom(n):
    out = np.empty(n.shape + (3,)); out[:] = NOT_SCORED
    m = n != 255; out[m] = PH(n[m].astype(int))[..., :3]
    return out
def rgb_density(pred, refa):
    ph = (refa == 1) & (pred != 1) & (pred != 255); pas = refa == 1
    H, W = (refa.shape[0] // CELL) * CELL, (refa.shape[1] // CELL) * CELL
    a = ph[:H, :W].reshape(H // CELL, CELL, W // CELL, CELL).sum((1, 3)); b = pas[:H, :W].reshape(H // CELL, CELL, W // CELL, CELL).sum((1, 3))
    sh = np.where(b >= 10, a / np.maximum(b, 1), np.nan)
    out = np.ones(sh.shape + (3,))
    for i in range(len(DCOL)):
        m = (sh >= DBINS[i]) & (sh < DBINS[i + 1]); out[m] = to_rgb(DCOL[i])
    return np.kron(out, np.ones((CELL, CELL, 1)))[:H, :W]          # back to pixel grid so boxes and scale bars match
def pct(x): return f"{100 * x:.1f}%"

# ---------------- geometry (mm, top-down) ----------------
W_MM = 188.8
GX = 6.0
S = (W_MM - 2 * GX) / 3
TITLE_H, TITLE_GAP, LINE = 3.6, 1.8, 4.3
LEG1_Y = 1.0
R1 = LEG1_Y + 5.2 + 7.0 + TITLE_H + TITLE_GAP                  # class legend, then row-1 titles (v2: +2 mm under the legend)
CB1_Y = R1 + S + 3.5                                            # density colour bar under (b, c)
R2 = CB1_Y + 2.0 + 4.2 + 3.5 + LINE + TITLE_H + TITLE_GAP      # (e) title takes two lines
LEG2_Y = R2 + S + 3.0
ZG = 3.0; NZ = 1 + len(ZM); ZW = (W_MM - (NZ - 1) * ZG) / NZ
R3 = LEG2_Y + 4 * 4.4 + 7.0 + 2 * TITLE_H + TITLE_GAP        # v2: +2.5 mm under the (d) model legend
LEG3_Y = R3 + ZW + 3.2
H_MM = LEG3_Y + 6.0                          # v2: the corner-value line now sits on the legend row
fig = plt.figure(figsize=(W_MM * ps.MM, H_MM * ps.MM))
def Y(yt): return H_MM - yt
def ax_mm(x, yt, w, h, off=True):
    a = fig.add_axes([x / W_MM, Y(yt + h) / H_MM, w / W_MM, h / H_MM])
    if off: a.set_xticks([]); a.set_yticks([])
    return a
def ftext(x, yt, s, **k):
    k.setdefault("fontsize", FS); k.setdefault("color", TXT); return fig.text(x / W_MM, Y(yt) / H_MM, s, **k)
def title(x, yt_top, s): ftext(x, yt_top - TITLE_GAP, s, ha="left", va="bottom", fontweight="bold", linespacing=1.0)
def frame(a, c="#9A9A9A"):
    for sp in a.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color(c)
def show(a, img):
    a.imshow(img, interpolation="nearest", extent=(0, img.shape[1], img.shape[0], 0)); a.set_xlim(0, img.shape[1]); a.set_ylim(img.shape[0], 0); frame(a)
def zoombox(a):
    a.add_patch(Rectangle((zc, zr), ZB, ZB, fill=False, ec="white", lw=2.2, zorder=5))
    a.add_patch(Rectangle((zc, zr), ZB, ZB, fill=False, ec="#111111", lw=0.9, zorder=6))
def scalebar(a, km, px_per_km, x0f=0.05, y0f=0.94):
    H, Wd = a.get_ylim()[0], a.get_xlim()[1]
    x0, y0, L = x0f * Wd, y0f * H, km * px_per_km
    a.plot([x0, x0 + L], [y0, y0], color="#111111", lw=2.0, solid_capstyle="butt", zorder=8,
           path_effects=[pe.Stroke(linewidth=4.0, foreground="white"), pe.Normal()])
    a.text(x0 + L + 0.025 * Wd, y0, f"{km} km", ha="left", va="center", fontsize=FS, zorder=8, path_effects=HALO)
def corner(a, s):
    a.text(0.965, 0.035, s, transform=a.transAxes, ha="right", va="bottom", fontsize=FS, zorder=9,
           bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.12", fc="white", ec="none", alpha=0.92))

xs = [0, S + GX, 2 * (S + GX)]
# ---- legend band: classes (row 1) and map reading (row 2) ----
hc = [Patch(fc=ps.CLASS_COLOR[c], ec="none", label=ps.CLASS_LABEL[c]) for c in CLASSES] + \
     [Patch(fc="white", ec="#9A9A9A", lw=0.6, label="Not scored")]
fig.legend(handles=hc, loc="upper center", ncol=6, bbox_to_anchor=(0.5, Y(LEG1_Y) / H_MM), handlelength=1.2,
           handleheight=0.9, handletextpad=0.4, columnspacing=1.3, borderaxespad=0.0, frameon=False)
# ---- row 1 ----
row1 = [(rgb_classes(ref), f"(a) Reference (ACI 2020), {WNAME}", None),
        (rgb_density(D["s2"], ref), "(b) XGBoost (S2)", "S2 + XGBoost"),
        (rgb_density(D["ae"], ref), "(c) AlphaEarth + XGBoost", "AlphaEarth + XGBoost")]
for x, (img, t, m) in zip(xs, row1):
    a = ax_mm(x, R1, S, S); show(a, img); zoombox(a); title(x, R1, t)
    if m is None:
        scalebar(a, 10, 1000 / 30.0)
        a.text(zc + ZB + 25, zr + ZB / 2, "(e-k)", ha="left", va="center", fontsize=FS, zorder=8, path_effects=HALO)
    else:
        corner(a, pct(float(WS.loc[WS.model == m, "phantom_share_of_pasture"].iloc[0])))
cbx = xs[1] + 0.10 * S; cbw = xs[2] + 0.90 * S - cbx
cb1 = ax_mm(cbx, CB1_Y, cbw, 2.0, off=False)
cmapD = ListedColormap(DCOL); edges = np.arange(len(DCOL) + 1)
cbD = fig.colorbar(ScalarMappable(norm=BoundaryNorm(edges, len(DCOL)), cmap=cmapD), cax=cb1, orientation="horizontal")
cbD.set_ticks(edges[:-1] + 0.5); cbD.set_ticklabels(["0", "< 5", "5\u201310", "10\u201325", "25\u201350", "> 50"])
cbD.ax.tick_params(labelsize=FS, length=0, width=0.5, pad=1.2); cbD.outline.set_linewidth(0.5)
ftext(cbx - 2.0, CB1_Y + 1.0, "Pasture Painted as a Crop,\n300 m Cells (%)", ha="right", va="center", fontweight="bold", linespacing=1.0)
# ---- row 2: (d) ledger over both windows ----
DW = 2 * S + GX
LX = xs[0] + 25.0; LWD = DW - 25.0 - 16.0
ad = ax_mm(LX, R2, LWD, S - 8.5, off=False)
title(xs[0], R2, "(d) Pixels Predicted per Crop Relative to ACI")
TIER_OFF = {"AlphaEarth": -0.26, "Foundation (S2)": -0.13, "Deep learning (S2)": 0.0, "Classical (S2)": 0.13, "Control": 0.26}
crops = ["Potatoes", "Barley", "Corn for Grain", "Wheat"]
y, yt, ylab = 0.0, [], []
ad.axvline(1.0, color="#333333", lw=0.8, zorder=1)
for c in crops:
    for w in ("NB_A", "NB_B"):
        ad.axhspan(y - 0.42, y + 0.42, color="#F3F3F3", lw=0, zorder=0)
        sub = LED[(LED.window == w) & (LED["class"] == c)]
        for m, _, t in ps.MODELS:
            r = sub[sub.model == m].iloc[0]
            big = m in ("S2 + XGBoost", "AlphaEarth + XGBoost")
            ad.plot(r.ratio, y + TIER_OFF[t], ps.MODEL_MARKER[m], ms=4.6 if big else 3.6, mfc=ps.TIER_COLOR[t],
                    mec="#111111" if big else "white", mew=0.7 if big else 0.3, zorder=4 if big else 3, clip_on=False)
        ad.text(-0.012, y, w[-1], ha="right", va="center", fontsize=FS, color=GREY, transform=ad.get_yaxis_transform())
        n = int(sub.ref_px.iloc[0])
        ad.text(1.02, y, f"{n:,}", ha="left", va="center", fontsize=FS, transform=ad.get_yaxis_transform())
        y -= 1
    yt.append(y + 1.5); ylab.append(ps.CLASS_LABEL[c].replace("Corn for grain", "Corn for\ngrain"))
    y -= 0.45
ad.set_xscale("log"); ad.set_xlim(0.1, 200)
ad.set_xticks([0.1, 1, 10, 100]); ad.set_xticklabels(["0.1", "1", "10", "100"]); ad.minorticks_off()
ad.set_yticks(yt); ad.set_yticklabels(ylab); ad.tick_params(axis="y", length=0, pad=17)
ad.set_ylim(y + 0.45 - 0.1, 1.25)
for sp in ("top", "right", "left"): ad.spines[sp].set_visible(False)
ad.text(1.02, 0.80, "ACI Pixels", ha="left", va="center", fontsize=FS, fontweight="bold", transform=ad.get_yaxis_transform())
ad.text(0.88, 0.80, "\u2190 Fewer than in ACI", ha="right", va="center", fontsize=FS, color=GREY)
ad.text(1.14, 0.80, "More than in ACI \u2192", ha="left", va="center", fontsize=FS, color=GREY)
# ---- row 2: (e) 12-model agreement on ACI pasture ----
a = ax_mm(xs[2], R2, S, S); show(a, rgb_phantom(D["zoom_nphantom"]))
title(xs[2], R2, "(e) Models Painting, 6 \u00d7 6 km Area")
cb_ax = ax_mm(xs[2] + 0.14 * S, LEG2_Y + 1.0, 0.84 * S, 2.0, off=False)
cb = fig.colorbar(ScalarMappable(norm=BoundaryNorm(np.arange(-0.5, 13.5, 1), 13), cmap=PH), cax=cb_ax, orientation="horizontal")
cb.set_ticks([0, 3, 6, 9, 12]); cb.ax.tick_params(labelsize=FS, length=1.8, width=0.5, pad=1.2); cb.outline.set_linewidth(0.5)
# model legend under (d): one column per tier group
order = [m for m, _, _ in ps.MODELS]
hm = [Line2D([], [], ls="none", marker=ps.MODEL_MARKER[m], ms=4.6 if m in ("S2 + XGBoost", "AlphaEarth + XGBoost") else 4.0,
             mfc=ps.TIER_COLOR[ps.tier_of(m)], mec="#111111" if m in ("S2 + XGBoost", "AlphaEarth + XGBoost") else "white",
             mew=0.7 if m in ("S2 + XGBoost", "AlphaEarth + XGBoost") else 0.3, label=ps.display(m)) for m in order]
fig.legend(handles=hm, loc="upper left", ncol=3, bbox_to_anchor=(xs[0] / W_MM, Y(LEG2_Y) / H_MM), handlelength=0.9,
           handletextpad=0.35, columnspacing=0.9, labelspacing=0.35, borderaxespad=0.0, frameon=False)
# ---- row 3: zoom strip ----
tiles = [("(f) Reference", rgb_classes(D["zoom_ref"]), None)]
for i, m in enumerate(ZM):
    nm = ps.display(m).replace("Prithvi-EO-2.0, fine-tuned", "Prithvi-EO-2.0,\nfine-tuned").replace("U-Net control, 24 channels", "U-Net control,\n24 channels") \
        .replace("AlphaEarth + XGBoost", "AlphaEarth +\nXGBoost").replace("U-Net (ResNet34)", "U-Net\n(ResNet34)").replace("XGBoost (S2)", "XGBoost\n(S2)")
    tiles.append((f"({'ghijk'[i]}) {nm}", rgb_quiet_loud(D["zoom"][i], D["zoom_ref"]), m))
for i, (t, img, m) in enumerate(tiles):
    x = i * (ZW + ZG); a = ax_mm(x, R3, ZW, ZW); show(a, img)
    ftext(x, R3 - TITLE_GAP, t, ha="left", va="bottom", fontweight="bold", linespacing=1.0)
    if m is not None:
        a.plot([0, ZB], [0, 0], color=ps.TIER_COLOR[ps.tier_of(m)], lw=4.0, solid_capstyle="butt", clip_on=False, zorder=9)
        corner(a, pct(float(ZS.loc[ZS.model == m, "phantom_share_zoom"].iloc[0])))
    else:
        scalebar(a, 2, 1000 / 30.0, x0f=0.06, y0f=0.90)
hq = [Patch(fc=tuple(1 - PALE * (1 - CLASS_RGB[1])), ec="none", label="Correct"),
      Patch(fc=ps.CLASS_COLOR["Barley"], ec="none", label="Wrong")]
fig.legend(handles=hq, loc="upper left", ncol=2, bbox_to_anchor=(0.0, Y(LEG3_Y) / H_MM), handlelength=1.2,
           handleheight=0.9, handletextpad=0.4, columnspacing=1.6, borderaxespad=0.0, frameon=False)
ftext(W_MM, LEG3_Y + 3.25, "Corner value in (b), (c) and (g-k): share of ACI pasture pixels painted as another crop", ha="right", va="center")

stem = f"Fig07_08_maps_New_Brunswick_{WIN}"
ps.save(fig, HERE / "out", stem)
print("saved", stem, f"| {W_MM:.0f} x {H_MM:.0f} mm")
