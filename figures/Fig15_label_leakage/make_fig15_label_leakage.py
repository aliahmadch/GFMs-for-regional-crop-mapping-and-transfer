"""Fig. 15, label-leakage check for AlphaEarth.

Inputs: data/ from fig13_prepare.py and fig13_chip_prepare.py (uses results/label_leakage). Output: out/
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style_v3_10pt as ps
ps.standard()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch, PathPatch, FancyArrowPatch
from matplotlib.collections import PatchCollection
from matplotlib.path import Path as MPath

VERSION = "v2_10pt"
FS, TXT, GREY = ps.TEXT_PT, "#1A1A1A", "#5A5A5A"
AE_C, S2_C = ps.TIER_COLOR["AlphaEarth"], "#4D4D4D"
AGREE_C, OTHER_C, DISP_C = "#DEDEDE", "#9A9A9A", "#C62828"
NODE_C, BAND_C = "#4D4D4D", "#EDEDED"
CLASSES = ps.CLASSES
CHIP_KEY, CHIP_DATE = "ON_49", 3
def sg(v):
    v = round(float(v), 2) + 0.0
    return "0.00" if v == 0 else f"{v:+.2f}".replace("-", "\u2212")
def dark(c, f=0.70): return tuple(f * v for v in to_rgb(c))

DATA = HERE / "data"
P = pd.read_csv(DATA / "fig13_points.csv")
G = pd.read_csv(DATA / "fig13_groups.csv")
T = pd.read_csv(DATA / "fig13_tests.csv")
K = pd.read_csv(DATA / "fig13_control.csv")
RO = pd.read_csv(DATA / "fig13_ruled_out.csv").iloc[0]
Z = np.load(DATA / "fig13_chips.npz")
t42 = T[T.seed == 42].iloc[0]
D = P[P.cat == "disputed"].copy()
# checks: numbers drawn must agree with the test table (seed 42) and be the same copy counts in every seed
assert len(D) == t42.n == 31
assert (D.s2_out == "aci").sum() == t42.s2_aci and (D.ae_out == "aci").sum() == t42.ae_aci
assert T.s2_aci.nunique() == 1 and T.ae_aci.nunique() == 1 and T.only_ae.nunique() == 1 and T.only_s2.nunique() == 1

# ---------------- geometry (mm, top-down) ----------------
W_MM, H_MM = 188.8, 205.5
def ax_mm(x, y, w, h): return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
def ftext(x, y, s, **k): return fig.text(x / W_MM, 1 - y / H_MM, s, **k)
LEG_Y1, LEG_Y2 = 2.6, 8.4
R1_T = 20.5                               # row 1 titles
A_X, A_W = 0.0, 88.0
B_X, B_W = 96.8, 92.0
R2_T = 82.5                               # row 2 titles
C_X, C_W = 0.0, 106.0
D_X, D_W = 128.0, 58.0                    # (d) axes (y title sits left of D_X)
R3_T = 161.5                              # row 3 title

fig = plt.figure(figsize=(W_MM * ps.MM, H_MM * ps.MM))

# ---------------- top legend: crops (ribbons, ACI chip), feature spaces ----------------
hc = [Patch(facecolor=ps.CLASS_COLOR[c], edgecolor=dark(ps.CLASS_COLOR[c]), lw=0.6, label=ps.CLASS_LABEL[c]) for c in CLASSES]
fig.legend(handles=hc, loc="center", ncol=5, bbox_to_anchor=(0.5, 1 - LEG_Y1 / H_MM), frameon=False,
           handlelength=1.2, handleheight=0.9, handletextpad=0.4, columnspacing=1.8, borderaxespad=0)
hs = [Line2D([], [], marker="o", ls="none", ms=6.5, mfc="white", mec=S2_C, mew=1.2, label="Sentinel-2 features (32)"),
      Line2D([], [], marker="o", ls="none", ms=6.5, mfc=AE_C, mec=AE_C, mew=0.6, label="AlphaEarth features (64)")]
fig.legend(handles=hs, loc="center", ncol=2, bbox_to_anchor=(0.5, 1 - LEG_Y2 / H_MM), frameon=False,
           handletextpad=0.3, columnspacing=2.4, borderaxespad=0)

# ---------------- (a) one real disputed point ----------------
AH = 50.0
axa = ax_mm(A_X, R1_T + 4.0, A_W, AH); axa.set_xlim(0, A_W); axa.set_ylim(AH, 0); axa.axis("off")
ftext(A_X, R1_T, "(a) One Disputed Field Point", fontsize=FS, fontweight="bold", va="bottom")
ck = CHIP_KEY
field_i, aci_i = int(Z[ck + "__field"]), int(Z[ck + "__aci_lab"])
s2p, aep = int(Z[ck + "__s2"]), int(Z[ck + "__ae"])
assert ((P.region + "_" + P.pid.astype(str)) == ck).any()
rgb = Z[ck + "__rgb"][CHIP_DATE]; lo, hi = np.nanpercentile(rgb, 2), np.nanpercentile(rgb, 98)
rgb = np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.85
aci = Z[ck + "__aci"]; cm = np.array([to_rgb(ps.CLASS_COLOR[c]) for c in CLASSES])
acimg = np.where(aci[..., None] >= 0, cm[np.clip(aci, 0, 4)], to_rgb("#E6E6E6"))
n = aci.shape[0]; CH, CY, X2 = 21.0, 3.0, 24.5
for x0, img in ((0.0, acimg), (X2, rgb)):
    axa.imshow(img, extent=(x0, x0 + CH, CY + CH, CY), interpolation="nearest", zorder=1)
    axa.add_patch(Rectangle((x0, CY), CH, CH, fill=False, lw=0.6, ec=GREY, zorder=2))
    px = CH / n; cx = x0 + (n // 2 + 0.5) * px; cy = CY + (n // 2 + 0.5) * px
    axa.add_patch(plt.Circle((cx, cy), 1.9 * px, fill=False, lw=1.6, ec="white", zorder=3))
    axa.add_patch(plt.Circle((cx, cy), 1.9 * px, fill=False, lw=0.7, ec="black", zorder=4))
for x0, head, val in ((0.0, "ACI Map", CLASSES[aci_i]), (X2, "Field Record", CLASSES[field_i])):
    axa.text(x0 + CH / 2, CY + CH + 4.2, head, ha="center", va="center", fontsize=FS, fontweight="bold")
    axa.text(x0 + CH / 2, CY + CH + 8.6, ps.CLASS_LABEL[val], ha="center", va="center", fontsize=FS)
BX, BWD, BH = 50.0, 37.5, 9.4
for y0, name, pred, col, fill in ((CY, "Sentinel-2 RF", s2p, S2_C, "white"), (CY + CH - BH, "AlphaEarth RF", aep, AE_C, "#E8ECF6")):
    axa.add_patch(FancyBboxPatch((BX, y0), BWD, BH, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=col, lw=1.0))
    axa.text(BX + BWD / 2, y0 + 2.9, name, ha="center", va="center", fontsize=FS, fontweight="bold")
    axa.text(BX + BWD / 2, y0 + 6.7, ps.CLASS_LABEL[CLASSES[pred]], ha="center", va="center", fontsize=FS)
    axa.add_patch(FancyArrowPatch((X2 + CH + 0.8, CY + CH / 2), (BX - 0.6, y0 + BH / 2), arrowstyle="-|>",
                                  mutation_scale=7, lw=0.8, color=GREY, shrinkA=0, shrinkB=0))
def side(pred): return "Sides with ACI" if pred == aci_i else ("Sides with Field" if pred == field_i else "Neither")
assert side(s2p) == side(aep)
axa.text(BX + BWD / 2, CY + CH + 4.2, "Both", ha="center", va="center", fontsize=FS, fontweight="bold")
axa.text(BX + BWD / 2, CY + CH + 8.6, side(aep), ha="center", va="center", fontsize=FS)

# ---------------- (b) all 1,800 field points ----------------
NR = 25; NCOL = int(np.ceil(len(P) / NR)); CELL = B_W / NCOL; GAP = 0.22 * CELL
BY = R1_T + 5.0
axb = ax_mm(B_X, BY, B_W, NR * CELL); axb.set_xlim(0, B_W); axb.set_ylim(NR * CELL, 0); axb.axis("off")
ftext(B_X, R1_T, "(b) Where the Test Has Power", fontsize=FS, fontweight="bold", va="bottom")
col = {"agree": AGREE_C, "other": OTHER_C, "disputed": DISP_C}
rects, fc = [], []
for i, c in zip(P.grid_index, P.cat):
    rects.append(Rectangle(((i // NR) * CELL + GAP / 2, (i % NR) * CELL + GAP / 2), CELL - GAP, CELL - GAP)); fc.append(col[c])
axb.add_collection(PatchCollection(rects, facecolor=fc, edgecolor="none"))
REG_NAME = {"ON": "Ontario", "NB": "New Brunswick", "PEI-east": "PEI East"}
yl = BY + NR * CELL + 4.2
for r in ["ON", "NB", "PEI-east"]:
    idx = P.grid_index[P.region == r]; c0, c1 = idx.min() // NR, idx.max() // NR + 1
    xc, ha = {"ON": (B_X, "left"), "NB": (B_X + (c0 + c1) / 2 * CELL, "center"), "PEI-east": (B_X + B_W, "right")}[r]
    ftext(xc, yl, f"{REG_NAME[r]} ({len(idx):,})", ha=ha, va="center", fontsize=FS)
    if r != "ON": axb.plot([c0 * CELL, c0 * CELL], [-0.6, NR * CELL + 0.6], color="white", lw=1.4, zorder=3)
n_cat = P.cat.value_counts()
hb = [Patch(facecolor=AGREE_C, label=f"Agrees ({n_cat['agree']:,})"),
      Patch(facecolor=OTHER_C, label=f"Non-Study Class ({n_cat['other']})"),
      Patch(facecolor=DISP_C, label=f"Disputed ({n_cat['disputed']})")]
fig.legend(handles=hb, loc="center", ncol=3, bbox_to_anchor=((B_X + B_W / 2 - 1.0) / W_MM, 1 - (yl + 6.6) / H_MM), frameon=False,
           handlelength=1.0, handleheight=0.9, handletextpad=0.35, columnspacing=0.6, borderaxespad=0)

# ---------------- (c) ribbons ----------------
CH_T = R2_T + 7.5                                   # column heads
CY0, UNIT, NGAP = R2_T + 12.0, 1.32, 3.0            # node top, mm per point, gap between nodes
LX, RX, NW = 40.0, 78.0, 3.2                        # node x (left edge), node width
OUTS = ["aci", "field", "neither"]
OUT_LABEL = {"aci": "Sides with ACI", "field": "Sides with Field", "neither": "Neither"}
axc = ax_mm(C_X, 0, C_W, H_MM); axc.set_xlim(0, C_W); axc.set_ylim(H_MM, 0); axc.axis("off")
ftext(C_X, R2_T, f"(c) Whom Each Model Sides With (n = {len(D)})", fontsize=FS, fontweight="bold", va="bottom")
axc.text(LX + NW / 2, CH_T, "Sentinel-2", ha="center", va="center", fontsize=FS, fontweight="bold")
axc.text(RX + NW / 2, CH_T, "AlphaEarth", ha="center", va="center", fontsize=FS, fontweight="bold")
D["crop_i"] = D.field.astype(int); oi = {o: i for i, o in enumerate(OUTS)}
D["so"], D["ao"] = D.s2_out.map(oi), D.ae_out.map(oi)
def node_tops(counts):
    tops, y = {}, CY0
    for o in OUTS: tops[o] = y; y += counts.get(o, 0) * UNIT + NGAP
    return tops
cl, cr = D.s2_out.value_counts().to_dict(), D.ae_out.value_counts().to_dict()
tl, tr = node_tops(cl), node_tops(cr)
L_ord = D.sort_values(["so", "ao", "crop_i", "region", "pid"]); R_ord = D.sort_values(["ao", "so", "crop_i", "region", "pid"])
ly, ry = {}, {}
for o in OUTS:
    for k, (_, r) in enumerate(L_ord[L_ord.s2_out == o].iterrows()): ly[(r.region, r.pid)] = tl[o] + k * UNIT
    for k, (_, r) in enumerate(R_ord[R_ord.ae_out == o].iterrows()): ry[(r.region, r.pid)] = tr[o] + k * UNIT
x0, x1 = LX + NW, RX; xm = (x0 + x1) / 2
for _, r in D.sort_values("so").iterrows():
    a, b = ly[(r.region, r.pid)], ry[(r.region, r.pid)]; moved = r.s2_out != r.ae_out
    verts = [(x0, a), (xm, a), (xm, b), (x1, b), (x1, b + UNIT), (xm, b + UNIT), (xm, a + UNIT), (x0, a + UNIT), (x0, a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    c = ps.CLASS_COLOR[CLASSES[r.crop_i]]
    axc.add_patch(PathPatch(MPath(verts, codes), fc=c, ec=dark(c, 0.55) if moved else "none", lw=0.5 if moved else 0,
                            alpha=1.0 if moved else 0.45, zorder=3 if moved else 2))
for o in OUTS:
    for xx, tt, cc in ((LX, tl, cl), (RX, tr, cr)):
        if cc.get(o, 0): axc.add_patch(Rectangle((xx, tt[o]), NW, cc[o] * UNIT, fc=NODE_C, ec="none", zorder=4))
    m = tl[o] + cl.get(o, 0) * UNIT / 2
    axc.text(LX - 1.6, m, f"{OUT_LABEL[o]} ({cl.get(o, 0)})", ha="right", va="center", fontsize=FS)
    if cr.get(o, 0):
        axc.text(RX + NW + 1.6, tr[o] + cr[o] * UNIT / 2 if o != "aci" else tr[o] + 2.0, f"{cr[o]}", ha="left", va="center", fontsize=FS)
# McNemar bracket: AlphaEarth 'Sides with ACI' count that exact McNemar would flag
fl = int(t42.flag_ae_aci); bx = RX + NW + 7.0; y_a, y_b = tr["aci"], tr["aci"] + fl * UNIT
axc.plot([bx - 1.4, bx, bx, bx - 1.4], [y_a, y_a, y_b, y_b], color=DISP_C, lw=0.9, ls=(0, (2.2, 1.4)), zorder=5)
axc.text(bx + 1.4, (y_a + y_b) / 2, "Smallest Flagged Leak", rotation=90, ha="left", va="center", fontsize=FS, color=DISP_C)
C_BOTTOM = max(tl["neither"] + cl.get("neither", 0) * UNIT, tr["neither"] + cr.get("neither", 0) * UNIT)
assert C_BOTTOM + 12 < R3_T, C_BOTTOM
ftext(C_X + (LX + RX + NW) / 2, C_BOTTOM + 6.0,
      f"McNemar p = {t42.mcnemar_p:.2f}; difference {sg(t42['diff'])} (95% interval {sg(t42.ci_lo)} to {sg(t42.ci_hi).lstrip('+')})",
      ha="center", va="center", fontsize=FS)

# ---------------- (d) planted-leak ruler ----------------
DY, DH = R2_T + 7.5, 40.0
axd = ax_mm(D_X, DY, D_W, DH)
ftext(D_X - 16.0, R2_T, "(d) A Planted Leak as a Ruler", fontsize=FS, fontweight="bold", va="bottom")
bound = RO.bound
axd.axhspan(bound, 1.06, color=BAND_C, lw=0, zorder=0)
axd.text(0.03, 1.025, "Ruled Out", transform=axd.get_yaxis_transform(), ha="left", va="top", fontsize=FS, color=GREY)
for sp, c, mfc, ls in (("Sentinel-2", S2_C, "white", (0, (3, 1.6))), ("AlphaEarth", AE_C, AE_C, "-")):
    k = K[K.space == sp].groupby("strength").share.agg(["mean", "min", "max"]).reset_index()
    axd.vlines(k.strength, k["min"], k["max"], color=c, lw=0.8, zorder=2)
    axd.plot(k.strength, k["mean"], color=c, lw=1.2, ls=ls, zorder=3)
    axd.plot(k.strength, k["mean"], "o", ms=4.6, mfc=mfc, mec=c, mew=1.0, ls="none", zorder=4)
xs = RO.first_strength_above
ys = K[(K.space == "AlphaEarth") & (np.isclose(K.strength, xs))].share.mean(); assert ys > bound
axd.plot([xs, xs], [0.3, ys], color=GREY, lw=0.8, ls=(0, (1, 1.4)), zorder=1)
axd.text(xs + 0.02, 0.335, f"{xs:.1f}", ha="left", va="center", fontsize=FS, color=GREY)
axd.set_xlim(-0.04, 1.04); axd.set_ylim(0.3, 1.04)
axd.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); axd.set_yticks([0.4, 0.6, 0.8, 1.0])
axd.set_xlabel("Planted Leak Strength", labelpad=3)
axd.set_ylabel("Share Siding with ACI", labelpad=3)
k0 = K[(K.strength == 0)].share.mean()
axd.annotate("No Leak", xy=(0, k0), xytext=(0.13, 0.36), fontsize=FS, ha="left", va="center",
             arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY, shrinkA=1, shrinkB=3))

# ---------------- (e) agreement with the field record ----------------
EY, EH = R3_T + 6.5, 24.0
E_X, E_W = 60.0, 124.0
axe = ax_mm(E_X, EY, E_W, EH)
ftext(0, R3_T, "(e) Agreement with the Field Record", fontsize=FS, fontweight="bold", va="bottom")
g42 = G[G.seed == 42].set_index("group")
ROWS = [("all", "All Field Points"), ("agree", "ACI Agrees"), ("other", "ACI Non-Study Class"), ("disputed", "Disputed")]
for j, (g, lab) in enumerate(ROWS):
    r = g42.loc[g]; y = len(ROWS) - 1 - j
    axe.plot([r.s2_acc, r.ae_acc], [y, y], color="#9A9A9A", lw=1.4, zorder=1, solid_capstyle="butt")
    axe.plot(r.s2_acc, y, "o", ms=6.5, mfc="white", mec=S2_C, mew=1.2, zorder=3)
    axe.plot(r.ae_acc, y, "o", ms=6.5, mfc=AE_C, mec=AE_C, mew=0.6, zorder=3)
    fmt = (lambda v, nc: f"{nc}/{int(r.n)}") if g == "disputed" else (lambda v, nc: f"{v:.3f}")
    axe.text(r.s2_acc - 0.012, y, fmt(r.s2_acc, int(r.s2_correct)), ha="right", va="center", fontsize=FS)
    axe.text(r.ae_acc + 0.012, y, fmt(r.ae_acc, int(r.ae_correct)), ha="left", va="center", fontsize=FS)
    ftext(E_X - 3.0, EY + EH * (j + 0.5) / len(ROWS), f"{lab} ({int(r.n):,})", ha="right", va="center", fontsize=FS)
axe.set_ylim(-0.5, len(ROWS) - 0.5); axe.set_yticks([]); axe.spines["left"].set_visible(False)
axe.set_xlim(0.3, 1.0); axe.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
axe.set_xlabel("Share of Points Matching the Field Record", labelpad=3)
for xv in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]: axe.axvline(xv, color="#F0F0F0", lw=0.6, zorder=0)

OUTD = HERE / "out"
stem = "Fig15_label_leakage"
ps.save(fig, OUTD, stem)
# plotted values
D[["region", "pid", "field", "aci", "s2", "ae", "s2_out", "ae_out"]].to_csv(OUTD / f"{stem}_ribbons.csv", index=False)
K.groupby(["space", "strength"]).share.agg(["mean", "min", "max"]).reset_index().to_csv(OUTD / f"{stem}_control.csv", index=False)
g42.reset_index().to_csv(OUTD / f"{stem}_agreement.csv", index=False)
from PIL import Image
im = Image.open(OUTD / f"{stem}.png"); print("PNG", im.size, "->", round(im.size[0] / 600 * 25.4, 1), "x", round(im.size[1] / 600 * 25.4, 1), "mm")
