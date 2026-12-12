"""Figs. 5 and 6, prediction maps for the Ontario test windows (A and B).

Inputs: data/ from fig5_maps_prepare.py. Set WIN below to choose the window. Output: out/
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
from matplotlib.cm import ScalarMappable

WIN = sys.argv[1] if len(sys.argv) > 1 else "ON_A"
OTHER = "ON_B" if WIN == "ON_A" else "ON_A"
VERSION = "v2_10pt"
FS, TXT, GREY = ps.TEXT_PT, "#1A1A1A", "#6B6B6B"
CLASSES = ps.CLASSES
CLASS_RGB = np.array([to_rgb(ps.CLASS_COLOR[c]) for c in CLASSES])
NOT_SCORED = np.array(to_rgb("#FFFFFF"))
STATE = [("Both correct", "#D2D2D2"), ("Only AlphaEarth correct", ps.TIER_COLOR["AlphaEarth"]),
         ("Only Sentinel-2 correct", ps.TIER_COLOR["Classical (S2)"]), ("Both wrong", "#A3172E")]
CONS = ListedColormap(plt.get_cmap("magma")(np.linspace(0.12, 0.97, 13)))      # 0 models correct = dark, 12 = light
PALE = 0.38                                                                    # share of class colour kept for correct pixels

D = np.load(HERE / "data" / f"fig5_maps_{WIN}.npz", allow_pickle=False)
LED = pd.concat([pd.read_csv(HERE / "data" / f"fig5_maps_{w}_ledger.csv") for w in (WIN, OTHER)])
ZS = pd.read_csv(HERE / "data" / f"fig5_maps_{WIN}_zoom_scores.csv")
ref = D["ref"]; zr, zc, ZB = D["zoom_rc"]; ZM = list(D["zoom_models"])
WNAME = WIN.replace("_", " ")

def rgb_classes(a):
    out = np.empty(a.shape + (3,)); out[:] = NOT_SCORED
    for k in range(5): out[a == k] = CLASS_RGB[k]
    return out
def rgb_scored(pred, refa):                       # class colours on scored pixels only
    out = rgb_classes(pred); out[refa == 255] = NOT_SCORED; return out
def rgb_state(st):
    out = np.empty(st.shape + (3,)); out[:] = NOT_SCORED
    for k, (_, c) in enumerate(STATE): out[st == k] = to_rgb(c)
    return out
def rgb_quiet_loud(pred, refa):                   # correct = pale class colour, wrong = full colour of predicted class
    out = np.empty(pred.shape + (3,)); out[:] = NOT_SCORED
    ok = (pred == refa) & (refa != 255); bad = (pred != refa) & (refa != 255)
    for k in range(5):
        out[ok & (refa == k)] = 1 - PALE * (1 - CLASS_RGB[k])
        out[bad & (pred == k)] = CLASS_RGB[k]
    return out

# ---------------- geometry (mm, top-down) ----------------
W_MM = 188.8                               # content width; bbox-tight padding brings the file to <= 190 mm
GX = 6.0                                   # gap between the three columns of rows 1-2
S = (W_MM - 2 * GX) / 3                    # map side (windows are ~square)
TITLE_H, TITLE_GAP = 3.6, 1.8
LEG1_Y = 1.0                               # class legend band
R1 = LEG1_Y + 5.5 + 7.0 + TITLE_H + TITLE_GAP          # top of row-1 maps (v2: +2 mm under the class legend)
R2 = R1 + S + 7.0 + TITLE_H + TITLE_GAP                # top of row-2 maps
LEG2_Y = R2 + S + 5.0                                   # state legend / colour bar band (under row 2; v2: +2 mm above)
ZG = 3.0; NZ = 1 + len(ZM); ZW = (W_MM - (NZ - 1) * ZG) / NZ
R3 = LEG2_Y + 14.5 + 2 * TITLE_H + TITLE_GAP           # top of zoom tiles (two-line titles; v2: +2.5 mm under the (d) legend)
LEG3_Y = R3 + ZW + 3.2
H_MM = LEG3_Y + 6.0
fig = plt.figure(figsize=(W_MM * ps.MM, H_MM * ps.MM))
def Y(yt): return H_MM - yt
def ax_mm(x, yt, w, h, off=True):
    a = fig.add_axes([x / W_MM, Y(yt + h) / H_MM, w / W_MM, h / H_MM])
    if off: a.set_xticks([]); a.set_yticks([])
    return a
def ftext(x, yt, s, **k):
    k.setdefault("fontsize", FS); k.setdefault("color", TXT); return fig.text(x / W_MM, Y(yt) / H_MM, s, **k)
def title(x, yt_top_of_axes, s): ftext(x, yt_top_of_axes - TITLE_GAP, s, ha="left", va="bottom", fontweight="bold")
def frame(a, c="#9A9A9A"):
    for sp in a.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color(c)
def show(a, img):
    a.imshow(img, interpolation="nearest", extent=(0, img.shape[1], img.shape[0], 0)); a.set_xlim(0, img.shape[1]); a.set_ylim(img.shape[0], 0); frame(a)
def zoombox(a):
    a.add_patch(Rectangle((zc, zr), ZB, ZB, fill=False, ec="white", lw=2.2, zorder=5))
    a.add_patch(Rectangle((zc, zr), ZB, ZB, fill=False, ec="#111111", lw=0.9, zorder=6))
def scalebar(a, km, px_per_km, x0f=0.05, y0f=0.94):
    from matplotlib import patheffects as pe
    H, Wd = a.get_ylim()[0], a.get_xlim()[1]
    x0, y0, L = x0f * Wd, y0f * H, km * px_per_km
    halo = [pe.withStroke(linewidth=3.2, foreground="white")]
    a.plot([x0, x0 + L], [y0, y0], color="#111111", lw=2.0, solid_capstyle="butt", zorder=8,
           path_effects=[pe.Stroke(linewidth=4.0, foreground="white"), pe.Normal()])
    a.text(x0 + L + 0.025 * Wd, y0, f"{km} km", ha="left", va="center", fontsize=FS, zorder=8, path_effects=halo)

xs = [0, S + GX, 2 * (S + GX)]
# ---- class legend (top band) ----
hc = [Patch(fc=ps.CLASS_COLOR[c], ec="none", label=ps.CLASS_LABEL[c]) for c in CLASSES] + \
     [Patch(fc="white", ec="#9A9A9A", lw=0.6, label="Not scored")]
fig.legend(handles=hc, loc="upper center", ncol=6, bbox_to_anchor=(0.5, Y(LEG1_Y) / H_MM), handlelength=1.2,
           handleheight=0.9, handletextpad=0.4, columnspacing=1.3, borderaxespad=0.0, frameon=False)
# ---- row 1: reference and two models ----
for x, (img, t) in zip(xs, [(rgb_classes(ref), f"(a) Reference (ACI 2020), {WNAME}"),
                            (rgb_scored(D["s2"], ref), "(b) XGBoost (S2)"),
                            (rgb_scored(D["ae"], ref), "(c) AlphaEarth + XGBoost")]):
    a = ax_mm(x, R1, S, S); show(a, img); zoombox(a); title(x, R1, t)
    if x == 0: scalebar(a, 10, 1000 / 30.0)
    if x == 0:                                   # name the zoom area once, next to its box
        from matplotlib import patheffects as pe
        a.text(zc + ZB + 25, zr + ZB / 2, "(g-l)", ha="left", va="center", fontsize=FS, zorder=8,
               path_effects=[pe.withStroke(linewidth=3.2, foreground="white")])
# ---- row 2 ----
a = ax_mm(xs[0], R2, S, S); show(a, rgb_state(D["state"])); zoombox(a); title(xs[0], R2, "(d) Which Model Is Correct")
# (e) ledger: stacked bars per class, this window and the other
LX = xs[1] + 21.0; LW = S - 21.0 - 1.0
ae_ = ax_mm(LX, R2 + 1.0, LW, S - 9.5, off=False); title(xs[1], R2, "(e) Reference Pixels per Class")
rows = CLASSES + ["All"]; y = 0; yt, ylab = [], []
for c in rows:
    for w in ("ON_A", "ON_B"):                # fixed order: A above B
        r = LED[(LED.window == w) & (LED["class"] == c)].iloc[0]; left = 0
        for k, key in enumerate(["both_correct", "only_alphaearth", "only_sentinel2", "both_wrong"]):
            ae_.barh(y, 100 * r[key], left=left, height=0.78, color=STATE[k][1], ec="white", lw=0.4); left += 100 * r[key]
        ae_.text(-1.5, y, w[-1], ha="right", va="center", fontsize=FS, color=GREY)
        y -= 1
    yt.append(y + 1.5); ylab.append(ps.CLASS_LABEL.get(c, c).replace("Pasture and forages", "Pasture and\nforages").replace("Corn for grain", "Corn for\ngrain"))
    y -= 0.55
ae_.set_yticks(yt); ae_.set_yticklabels(ylab); ae_.tick_params(axis="y", length=0, pad=12)
ae_.set_xlim(0, 100); ae_.set_xticks([0, 50, 100]); ae_.set_ylim(y + 0.4, 0.6)
for sp in ("top", "right", "left"): ae_.spines[sp].set_visible(False)
ae_.set_xlabel("Share (%)", labelpad=2)
# (f) consensus
a = ax_mm(xs[2], R2, S, S); title(xs[2], R2, "(f) Number of Models Correct")
nc = D["ncorrect"].astype(float); img = CONS(np.clip(nc, 0, 12) / 12.0)[..., :3]; img[D["ncorrect"] == 255] = NOT_SCORED
show(a, img); zoombox(a)
cb_ax = ax_mm(xs[2] + 0.12 * S, LEG2_Y + 1.0, 0.76 * S, 2.0, off=False)
cb = fig.colorbar(ScalarMappable(norm=BoundaryNorm(np.arange(-0.5, 13.5, 1), 13), cmap=CONS), cax=cb_ax, orientation="horizontal")
cb.set_ticks([0, 3, 6, 9, 12]); cb.ax.tick_params(labelsize=FS, length=1.8, width=0.5, pad=1.2); cb.outline.set_linewidth(0.5)
# state legend under (d) and (e)
hs = [Patch(fc=c, ec="none", label=l) for l, c in STATE]
fig.legend(handles=hs, loc="upper left", ncol=2, bbox_to_anchor=(xs[0] / W_MM, Y(LEG2_Y) / H_MM), handlelength=1.2,
           handleheight=0.9, handletextpad=0.4, columnspacing=1.6, labelspacing=0.35, borderaxespad=0.0, frameon=False)
# ---- row 3: zoom strip ----
tiles = [("(g) Reference", rgb_classes(D["zoom_ref"]), None)]
for i, m in enumerate(ZM):
    nm = ps.display(m).replace("Prithvi-EO-2.0, fine-tuned", "Prithvi-EO-2.0,\nfine-tuned").replace("U-Net control, 24 channels", "U-Net control,\n24 channels") \
        .replace("AlphaEarth + XGBoost", "AlphaEarth +\nXGBoost").replace("U-Net (ResNet34)", "U-Net\n(ResNet34)").replace("XGBoost (S2)", "XGBoost\n(S2)")
    tiles.append((f"({'hijkl'[i]}) {nm}", rgb_quiet_loud(D["zoom"][i], D["zoom_ref"]), m))
for i, (t, img, m) in enumerate(tiles):
    x = i * (ZW + ZG); a = ax_mm(x, R3, ZW, ZW); show(a, img)
    ftext(x, R3 - TITLE_GAP, t, ha="left", va="bottom", fontweight="bold", linespacing=1.0)
    if m is not None:
        a.plot([0, ZB], [0, 0], color=ps.TIER_COLOR[ps.tier_of(m)], lw=4.0, solid_capstyle="butt", clip_on=False, zorder=9)
    else:
        scalebar(a, 2, 1000 / 30.0, x0f=0.06, y0f=0.90)
# zoom legend (bottom band)
hz = [Patch(fc=tuple(1 - PALE * (1 - CLASS_RGB[1])), ec="none", label="Correct"),
      Patch(fc=ps.CLASS_COLOR["Pasture and Forages"], ec="none", label="Wrong"),
]
fig.legend(handles=hz[:2], loc="upper left", ncol=2, bbox_to_anchor=(0.0, Y(LEG3_Y) / H_MM), handlelength=1.2, handleheight=0.9,
           handletextpad=0.4, columnspacing=1.6, borderaxespad=0.0, frameon=False)

stem = f"Fig05_06_maps_Ontario_{WIN}"
ps.save(fig, HERE / "out", stem)
print("saved", stem, f"| {W_MM:.0f} x {H_MM:.0f} mm")
