"""Fig. 12, per-crop accuracy loss against feature-space shift measures.

Inputs: data/ from fig10_prepare.py (uses results/shift_vs_drop). Output: out/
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
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib import patheffects as pe
from matplotlib.transforms import blended_transform_factory as blend

VERSION = "v2_10pt"
FS, TXT, GREY = ps.TEXT_PT, "#1A1A1A", "#6B6B6B"
STRUCT, OFFS = "#1A1A1A", "#8C8C8C"           # ruler colours: class-structure loss (black), centroid offset (grey)
WHISK, BAND, ZL = "#CFCFCF", "#ECECEC", "#BDBDBD"
CLASSES = ps.CLASSES
REG_MARK = {"ON": "o", "NB": "^"}
REG_NAME = {"ON": "Ontario", "NB": "New Brunswick"}
HALO = [pe.withStroke(linewidth=3.0, foreground="white")]
def dark(c, f=0.72): return tuple(f * v for v in to_rgb(c))

U = pd.read_csv(HERE / "data" / "fig10_units.csv")
RHO = pd.read_csv(HERE / "data" / "fig10_rho.csv")
FIT = pd.read_csv(HERE / "data" / "fig10_fit.csv")
def unit(space, t, c): return U[(U.space == space) & (U.target == t) & (U.cls == c)].iloc[0]
def rho(key, pred):
    r = RHO[(RHO.key == key) & (RHO.predictor == pred)].iloc[0]; return r.rho, r.lo95, r.hi95, int(r.n)
def num(v): return f"{v:.2f}".replace("-", "−")

# ---------------- geometry (mm, top-down) ----------------
W_MM, H_MM = 188.8, 174.5
def ax_mm(x, y, w, h): return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
def ftext(x, y, s, **k): return fig.text(x / W_MM, 1 - y / H_MM, s, **k)
LEG_Y1, LEG_Y2 = 2.6, 8.2                    # top legend rows (centre)
R1_Y, R1_H = 21.0, 56.0                      # (a)-(c) axes
A_X, A_W = 0.0, 40.0
B_X, C_X, BC_W = 58.0, 129.0, 57.5
BCLEG_Y = R1_Y + R1_H + 16.0
R2_Y, R2_H = 108.5, 46.0                     # (d), (e) axes
D_X, D_W = 40.5, 45.0                        # (d) labels sit left of D_X; n column right of D_X + D_W
E_X, E_W = 138.5, 48.0
XL2_Y = R2_Y + R2_H + 8.8                    # shared x title of (d, e)
LEG3_Y = XL2_Y + 6.6

fig = plt.figure(figsize=(W_MM * ps.MM, H_MM * ps.MM))

# ---------------- top legend: crops, regions, spaces ----------------
hc = [Line2D([], [], marker="o", ls="none", ms=6.5, mfc=ps.CLASS_COLOR[c], mec=dark(ps.CLASS_COLOR[c]), mew=0.6,
             label=ps.CLASS_LABEL[c]) for c in CLASSES]
fig.legend(handles=hc, loc="center", ncol=5, bbox_to_anchor=(0.5, 1 - LEG_Y1 / H_MM), frameon=False,
           handletextpad=0.3, columnspacing=1.8, borderaxespad=0)
hr = [Line2D([], [], marker="o", ls="none", ms=6.5, mfc="#BDBDBD", mec="#555555", mew=0.7, label="Ontario"),
      Line2D([], [], marker="^", ls="none", ms=6.8, mfc="#BDBDBD", mec="#555555", mew=0.7, label="New Brunswick"),
      Line2D([], [], marker="o", ls="none", ms=6.5, mfc="white", mec="#555555", mew=1.2, label="Sentinel-2 space (open)"),
      Line2D([], [], marker="o", ls="none", ms=6.5, mfc="#555555", mec="#333333", mew=0.6, label="AlphaEarth space (filled)")]
fig.legend(handles=hr, loc="center", ncol=4, bbox_to_anchor=(0.5, 1 - LEG_Y2 / H_MM), frameon=False,
           handletextpad=0.3, columnspacing=1.8, borderaxespad=0)

# ---------------- (a) schematic ----------------
axa = ax_mm(A_X, R1_Y, A_W, R1_H + 10); axa.set_xlim(0, 10); axa.set_ylim(0, 16.5); axa.axis("off")
axa.set_title("(a) Offset vs Crop Order", loc="left", fontsize=FS, fontweight="bold", pad=6)
SK = ["Potatoes", "Corn for Grain", "Wheat"]
rs = np.random.default_rng(3); JIT = np.clip(rs.normal(0, 1, (3, 9, 2)), -2, 2) * 0.28
def scene(y0, targets, text):
    xs = [1.8, 5.0, 8.2]
    for k, c in enumerate(SK):                                   # PEI crop centres (rings)
        axa.plot(xs[k], y0, "o", ms=8.5, mfc="white", mec=dark(ps.CLASS_COLOR[c], 0.85), mew=1.6, zorder=4)
    for k, c in enumerate(SK):                                   # target pixels + arrow from the PEI centre
        tx, ty = targets[k]
        axa.scatter(tx + JIT[k, :, 0], ty + JIT[k, :, 1], s=5, color=ps.CLASS_COLOR[c], lw=0, zorder=3)
        axa.add_patch(FancyArrowPatch((xs[k], y0), (tx, ty), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                      color="#6E6E6E", shrinkA=5.5, shrinkB=3.5, zorder=5))
    axa.text(5.0, y0 - 1.1, text, ha="center", va="top", fontsize=FS, linespacing=1.15)
scene(11.0, [(1.8, 15.4), (5.0, 15.4), (8.2, 15.4)], "Large offset,\ncrop order kept")
axa.plot([0.4, 9.6], [7.0, 7.0], color="#DADADA", lw=0.7)
scene(3.5, [(1.95, 4.75), (8.0, 4.95), (5.2, 5.0)], "Small offset,\ncrops swap places")

# ---------------- (b), (c) ----------------
YL = (-0.20, 1.02)
def drop_panel(ax, xcol, key, letter, title, xlim, xticks, fitcol):
    ax.set_xlim(*xlim); ax.set_ylim(*YL)
    ax.axhline(0, color=ZL, lw=0.6, zorder=0)
    f = FIT[FIT.predictor == xcol]
    ax.fill_between(f.x, f.lo95, f.hi95, color=BAND, lw=0, zorder=0.5)
    ax.plot(f.x, f.fit, color=fitcol, lw=1.1, zorder=1, solid_capstyle="butt")
    for t in ("ON", "NB"):
        for c in CLASSES:
            s, a = unit("Sentinel-2", t, c), unit("AlphaEarth", t, c); col = ps.CLASS_COLOR[c]
            for u in (s, a):
                ax.plot([u[xcol]] * 2, [u.recall_drop_min, u.recall_drop_max], color=WHISK, lw=0.9, zorder=1.5,
                        solid_capstyle="butt")
            ax.add_patch(FancyArrowPatch((s[xcol], s.recall_drop), (a[xcol], a.recall_drop), arrowstyle="-|>",
                                         mutation_scale=7.5, lw=1.15, color=dark(col, 0.8), shrinkA=3.6, shrinkB=4.2,
                                         zorder=3))
            ms = 6.3 if t == "ON" else 6.8
            ax.plot(s[xcol], s.recall_drop, REG_MARK[t], ms=ms, mfc="white", mec=dark(col, 0.8), mew=1.25, zorder=4)
            ax.plot(a[xcol], a.recall_drop, REG_MARK[t], ms=ms, mfc=col, mec=dark(col, 0.6), mew=0.6, zorder=4)
    r, lo, hi, n = rho(key, xcol)
    ax.text(0.5, 0.985, f"ρ = {num(r)} ({num(lo)} to {num(hi)}), n = {n}", transform=ax.transAxes,
            ha="center", va="top", fontsize=FS, color=TXT, path_effects=HALO, zorder=6)
    ax.set_xticks(xticks); ax.set_xticklabels([("%g" % v) if v else "0" for v in xticks])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=FS, fontweight="bold", pad=6)
axb = ax_mm(B_X, R1_Y, BC_W, R1_H); axc = ax_mm(C_X, R1_Y, BC_W, R1_H)
drop_panel(axb, "offset", "all_recall", "b", "Drop vs Centroid Offset", (0.2, 1.9), [0.5, 1.0, 1.5], OFFS)
drop_panel(axc, "structure_loss", "all_recall", "c", "Drop vs Class-structure Loss", (-0.16, 0.84),
           [0, 0.2, 0.4, 0.6, 0.8], STRUCT)
axb.set_xticklabels(["0.5", "1.0", "1.5"])
axb.set_xlabel("Centroid Offset", labelpad=4); axc.set_xlabel("Class-structure Loss", labelpad=4)
ftext(B_X - 10.5, R1_Y + R1_H / 2, "Recall Drop (PEI)", rotation=90, ha="center", va="center",
      fontsize=FS, fontweight="bold")
# the two pairs named in the text: Ontario wheat, New Brunswick potatoes (same label place relative to the AlphaEarth end)
LAB = {("ON", "Wheat"): "Ontario wheat", ("NB", "Potatoes"): "New Brunswick potatoes"}
LPOS = {"offset": {("ON", "Wheat"): (0.0, -0.075, "center", "top", False), ("NB", "Potatoes"): (0.0, 0.06, "center", "bottom", False)},
        "structure_loss": {("ON", "Wheat"): ("S2", 0.835, 0.30, "right", "top"),
                           ("NB", "Potatoes"): (0.02, 0.06, "right", "bottom", False)}}
for ax, xcol in ((axb, "offset"), (axc, "structure_loss")):
    for (t, c), s_ in LAB.items():
        pos = LPOS[xcol][(t, c)]
        if pos[0] == "S2":                       # placed at fixed data coordinates beside the Sentinel-2 end
            _, lx, ly, ha, va = pos
        else:
            a = unit("AlphaEarth", t, c); dx, dy, ha, va, _ = pos; lx, ly = a[xcol] + dx, a.recall_drop + dy
        ax.text(lx, ly, s_, ha=ha, va=va, fontsize=FS, color=TXT, linespacing=1.1,
                path_effects=HALO, zorder=6)
hbc = [Line2D([], [], color=WHISK, lw=2.2, label="Range over the models of the space"),
       (Patch(facecolor=BAND, edgecolor="none"), Line2D([], [], color="#555555", lw=1.1)),]
from matplotlib.legend_handler import HandlerTuple
fig.legend(handles=[hbc[0], hbc[1]], labels=["Range over the models of the space", "Theil-Sen fit, 95% band"],
           handler_map={tuple: HandlerTuple(ndivide=1)}, loc="center", ncol=2,
           bbox_to_anchor=(((B_X + C_X + BC_W) / 2) / W_MM, 1 - BCLEG_Y / H_MM), frameon=False,
           handletextpad=0.5, columnspacing=2.2, borderaxespad=0)

ha_ = [Line2D([], [], marker="o", ls="none", ms=7.5, mfc="white", mec="#555555", mew=1.4),
       Line2D([], [], marker=".", ls="none", ms=5, color="#555555")]
fig.legend(handles=ha_, labels=["PEI crop centre", "Target pixels"], loc="center left", ncol=1,
           bbox_to_anchor=(0.0, 1 - (R1_Y + R1_H + 13.5 + 1.2) / H_MM), frameon=False, handletextpad=0.4, labelspacing=0.35,
           borderaxespad=0)

# ---------------- (d), (e) ----------------
POOL = ["all_recall", "all_f1", "on", "nb", "big", "s2", "ae", "change"]
PLAB = {"all_recall": "All units, recall", "all_f1": "All units, F1", "on": "Ontario", "nb": "New Brunswick",
        "big": "Crops ≥ 20,000 px", "s2": "Sentinel-2 space", "ae": "AlphaEarth space",
        "change": "Change S2 → AlphaEarth"}
def rho_axis(ax):
    ax.set_xlim(-1.0, 1.0); ax.axvline(0, color=ZL, lw=0.7, ls=(0, (3, 2)), zorder=0)
    for v in (-0.5, 0.5): ax.axvline(v, color="#F0F0F0", lw=0.6, zorder=0)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
axd = ax_mm(D_X, R2_Y, D_W, R2_H); rho_axis(axd)
yd = np.arange(len(POOL))[::-1]; DY = 0.17
for y, k in zip(yd, POOL):
    for pred, dy in (("structure_loss", DY), ("offset", -DY)):
        r, lo, hi, n = rho(k, pred)
        col = STRUCT if pred == "structure_loss" else OFFS
        axd.plot([lo, hi], [y + dy] * 2, color=col, lw=1.1, solid_capstyle="butt", zorder=2)
        if pred == "structure_loss":
            axd.plot(r, y + dy, "o", ms=5.6, mfc=STRUCT, mec=STRUCT, zorder=3)
        else:
            axd.plot(r, y + dy, "o", ms=5.6, mfc="white", mec=OFFS, mew=1.3, zorder=3)
    axd.text(1.0, y, f"  {n}", transform=blend(axd.transAxes, axd.transData), ha="left", va="center", fontsize=FS)
axd.text(1.0, len(POOL) - 0.35, "  n", transform=blend(axd.transAxes, axd.transData), ha="left", va="center",
         fontsize=FS, fontstyle="italic")
axd.set_ylim(-0.6, len(POOL) - 0.4); axd.set_yticks(yd); axd.set_yticklabels([PLAB[k] for k in POOL])
for i in (5.5, 3.5, 2.5, 0.5): axd.axhline(i, color="#E4E4E4", lw=0.6, zorder=0)   # groups: pooled, regions, size, spaces, change


axe = ax_mm(E_X, R2_Y, E_W, R2_H); rho_axis(axe)
MODELS = [m for m, _, _ in ps.MODELS]; ye = np.arange(len(MODELS))[::-1]
for y, m in zip(ye, MODELS):
    rs_, ro_ = rho(m, "structure_loss")[0], rho(m, "offset")[0]
    axe.plot([ro_, rs_], [y, y], color="#D5D5D5", lw=1.6, zorder=1, solid_capstyle="butt")
    axe.plot(rs_, y, "o", ms=5.6, mfc=STRUCT, mec=STRUCT, zorder=3)
    axe.plot(ro_, y, "o", ms=5.6, mfc="white", mec=OFFS, mew=1.3, zorder=3)
    axe.plot(-0.035, y, ps.MODEL_MARKER[m], ms=5.2, mfc=ps.TIER_COLOR[ps.tier_of(m)], mec="white", mew=0.4,
             transform=blend(axe.transAxes, axe.transData), clip_on=False, zorder=4)
axe.set_ylim(-0.6, len(MODELS) - 0.4); axe.set_yticks(ye); axe.set_yticklabels([ps.display(m) for m in MODELS])
axe.tick_params(axis="y", pad=13)
fig.canvas.draw(); rr = fig.canvas.get_renderer()
for ax_, t_ in ((axd, "(d) Pooled and Subset Tests"), (axe, "(e) Each Model Alone (n = 10)")):
    x0 = min(l.get_window_extent(rr).x0 for l in ax_.get_yticklabels()) / fig.bbox.width * W_MM
    ftext(0.0 if ax_ is axd else x0 - 4.0, R2_Y - 2.4, t_, ha="left", va="bottom", fontsize=FS, fontweight="bold")
ftext((D_X + E_X + E_W) / 2, XL2_Y, r"Spearman $\rho$ with the Recall Drop", ha="center", va="top", fontsize=FS,
      fontweight="bold")
hde = [Line2D([], [], marker="o", ls="none", ms=5.6, mfc=STRUCT, mec=STRUCT, label="Class-structure loss"),
       Line2D([], [], marker="o", ls="none", ms=5.6, mfc="white", mec=OFFS, mew=1.3, label="Centroid offset"),
       Line2D([], [], color="#555555", lw=1.1, label="95% bootstrap CI (d)")]
fig.legend(handles=hde, loc="center", ncol=3, bbox_to_anchor=(0.5, 1 - LEG3_Y / H_MM), frameon=False,
           handletextpad=0.4, columnspacing=2.2, borderaxespad=0)

stem = "Fig12_shift_vs_drop"
ps.save(fig, HERE / "out", stem)
pv = RHO.copy(); pv.to_csv(HERE / "out" / f"{stem}_plotted_rho.csv", index=False)
U.to_csv(HERE / "out" / f"{stem}_plotted_units.csv", index=False)
from PIL import Image
im = Image.open(HERE / "out" / f"{stem}.png"); print("saved", stem, "px", im.size, "mm",
      tuple(round(v / 600 * 25.4, 1) for v in im.size))
