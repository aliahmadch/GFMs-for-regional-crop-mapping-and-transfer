#!/usr/bin/env python3
"""Fig. 3, study design and workflow.

Inputs: data/fig3_assets.npz (fig3_prepare_assets.py) and data/fig3_panel_d.npz (fig3_prepare_panel_d.py).
Output: out/
"""

import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon
import matplotlib.patheffects as pe

# ==========================================================================
# CONFIG
# ==========================================================================
HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("FIG3_PROJECT", HERE.parents[1]))
FONT_DIR = Path(os.environ.get("FIG3_FONTS", HERE.parent / "_style" / "fonts"))
ASSETS = Path(os.environ.get("FIG3_ASSETS", HERE / "data"))
OUT = Path(os.environ.get("FIG3_OUTDIR", HERE / "out"))
PT = float(os.environ.get("FIG3_PT", "10"))
STEM = f"Fig3_methodological_framework_v6_{int(PT)}pt"

W_MM, H_MM = 190.0, 240.0
DPI = 600

SIZE = dict(letter=PT, title=PT, head=PT, body=PT, small=PT)

INK, MUTED, RULE, PAPER = "#1F1F1F", "#555555", "#A8A8A8", "#FFFFFF"
ACCENT = dict(A="#4A5866", B="#2F5D8A", C="#A8323E", D="#1E6B5C")       # one muted accent per stage
SPLIT = dict(training="#2F5D8A", validation="#86B1D9", test="#A8323E",
             buffer="#9B9B9B", none="#D9D9D9")
CLASSES = [  # index in the stacks, name, ACI code(s), colour
    (0, "Potatoes", "177", "#9969AA"),
    (1, "Pasture and forages", "122", "#69A55A"),
    (2, "Barley", "133", "#E2C64A"),
    (3, "Corn for grain", "147", "#EA8E2D"),
    (4, "Wheat", "140, 145, 146", "#C3A26B"),
]
TINT_ALPHA = 0.62                   # split colour over grey-scale S2 texture
AE_DESAT = 0.22                     # soften the PCA colours (display only)

# Study facts (Section 1 of the brief). Every number drawn comes from here.
F = dict(patch_px=224, patch_km="6.72", stride=112, n_pei=437, n_train=217, n_val=33,
         n_test=111, n_nb=62, n_on=133, test_pct=30, val_pct=12, buffer_km="6.72",
         trees=300, feats=32, chans=24, ae_ch=64, px_per_class="30,000",
         seeds=(42, 43, 44), n_models=12, scarcity=(10, 25, 50),
         gt_pei="1,937", gt_nb="1,422", gt_on="111", min_px="5,000", min_pts=20,
         dates=("1 May", "12 Jun", "24 Jul", "4 Sep"), days=42)

# Label anchor positions on the PEI split map (EPSG:3979 metres)
PEI_LABELS = dict(training=(2330000, 352000), validation=(2392000, 352500), test=(2441500, 284500))
SAMPLE_LABEL = (2352500, 330000)

# ==========================================================================
LABELS = []                         # every string drawn, for verify_fig3.py


def load_font():
    files = sorted(FONT_DIR.glob("Times New Roman*.ttf"))
    if not files:
        raise SystemExit(f"Times New Roman not found in {FONT_DIR}. Stopping.")
    for f in files:
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "custom",
                         "mathtext.rm": "Times New Roman", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "axes.linewidth": 0.5})
    found = font_manager.findfont("Times New Roman", fallback_to_default=False)
    if "Times New Roman" not in Path(found).name:
        raise SystemExit(f"Font resolved to {found}, not Times New Roman. Stopping.")


class Canvas:
    """Millimetre canvas: x to the right, y downward from the top-left corner."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), facecolor=PAPER)
        self.ax = self.fig.add_axes([0, 0, 1, 1], zorder=5)
        self.ax.set_xlim(0, W_MM); self.ax.set_ylim(H_MM, 0); self.ax.axis("off")
        self.ax.patch.set_alpha(0)
        self.bg = self.fig.add_axes([0, 0, 1, 1], zorder=0)
        self.bg.set_xlim(0, W_MM); self.bg.set_ylim(H_MM, 0); self.bg.axis("off")

    def axes(self, x, y, w, h, z=1):
        a = self.fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM], zorder=z)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.4); s.set_color("#6E6E6E")
        return a

    def text(self, x, y, s, size="body", bold=False, italic=False, color=INK, ha="left",
             va="baseline", src="wording", halo=False, ax=None, transform=None, z=8):
        kw = dict(fontsize=SIZE[size], fontweight="bold" if bold else "normal",
                  fontstyle="italic" if italic else "normal", color=color, ha=ha, va=va, zorder=z)
        tgt = ax or self.ax
        if halo:   # white outline drawn as a separate copy, so the PDF keeps the label as live text
            tgt.text(x, y, s, transform=transform or tgt.transData,
                     **{**kw, "color": "white", "zorder": z - 0.5,
                        "path_effects": [pe.Stroke(linewidth=1.8, foreground="white")]})
        t = tgt.text(x, y, s, transform=transform or tgt.transData, **kw)
        LABELS.append({"text": s, "pt": SIZE[size], "source": src})
        return t

    def rect(self, x, y, w, h, fc="none", ec=RULE, lw=0.5, ls="-", r=0.0, z=2, bg=False):
        if r:
            p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                               fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        else:
            p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        (self.bg if bg else self.ax).add_patch(p)
        return p

    def line(self, x1, y1, x2, y2, color=RULE, lw=0.5, ls="-", z=3):
        self.ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")

    def arrow(self, x1, y1, x2, y2, color=INK, lw=0.7, head=3.2, z=6, conn="arc3"):
        self.ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=f"-|>,head_length={head/10*1.6},head_width={head/10}",
                                          mutation_scale=10, color=color, lw=lw, zorder=z,
                                          shrinkA=0, shrinkB=0, connectionstyle=conn))

    def image(self, x, y, w, h, img, frame="#6E6E6E", lw=0.4, z=2, extent=None):
        a = self.axes(x, y, w, h, z=z)
        a.imshow(img, interpolation="antialiased", aspect="auto", extent=extent)
        for s in a.spines.values():
            s.set_color(frame); s.set_linewidth(lw)
        return a


def label_rgb(lab):
    rgb = np.full(lab.shape + (3,), 255, np.uint8)
    for i, _, _, c in CLASSES:
        rgb[lab == i] = [int(c[k:k + 2], 16) for k in (1, 3, 5)]
    return rgb


def hex2rgb(c):
    return np.array([int(c[k:k + 2], 16) for k in (1, 3, 5)], float)


def panel_head(cv, y, letter, title, sub):
    cv.text(3, y, letter, size="letter", bold=True, color=ACCENT[letter])
    t = cv.text(8.2, y, title, size="title", bold=True)
    cv.fig.canvas.draw()
    bb = t.get_window_extent().transformed(cv.ax.transData.inverted())
    if sub:
        cv.text(bb.x1 + 1.6, y, sub, size="body", color=MUTED)


# --------------------------------------------------------------------------
# Vertical anchors of the three panels (mm from the top); every y below is relative to these.
YA, YB, YC = 6.5, 56.0, 131.0
S_ = PT / 9.0                        # geometry scale for the text size
CHIP_H = 4.6 * S_                         # chip height for 9 pt text (v3: 3.6 for 7 pt)
LINE = 3.9 * S_                           # baseline-to-baseline for 9 pt (v3: ~3.1)


def text_x1(cv, t):
    cv.fig.canvas.draw()
    return t.get_window_extent().transformed(cv.ax.transData.inverted()).x1


def panel_a(cv, A):
    y0 = YA
    panel_head(cv, y0, "A", "Inputs, 2020", None)
    T, ty, yh = 22.0 if PT <= 9 else 21.0, y0 + 9.0, y0 + 6.8
    xs = [3.0, 26.0, 49.0, 72.0] if PT <= 9 else [3.0, 25.0, 47.0, 69.0]
    cv.text(3, yh, f"Sentinel-2 L2A, {F['days']}-day Median Composites", size="head", bold=True,
            src="brief 1A")
    yc = ty + T + 3.9
    for i, x in enumerate(xs):
        cv.image(x, ty, T, T, A["s2_rgb"][i])
        cv.text(x + T / 2, yc, F["dates"][i], size="body", ha="center", src="brief 1A dates")
    # AlphaEarth
    xa = 99.0 if PT <= 9 else 94.0
    cv.text(xa, yh, "AlphaEarth", size="head", bold=True)
    ae = A["ae_pc"].astype(float)
    ae = (1 - AE_DESAT) * ae + AE_DESAT * ae.mean(-1, keepdims=True)
    cv.image(xa, ty, T, T, ae.astype(np.uint8))
    cv.text(xa + T / 2, yc, f"{F['ae_ch']} channels", size="body", ha="center", src="brief 1A")
    cv.text(xa + T / 2, yc + LINE, "10 → 30 m", size="body", ha="center", src="brief 1A")
    # ACI labels
    xl = 124.5 if PT <= 9 else 118.0
    cv.text(xl, yh, "ACI Labels", size="head", bold=True)
    cv.image(xl, ty, T, T, label_rgb(A["aci"]))
    cv.text(xl + T / 2, yc, "5 classes", size="body", ha="center", src="brief 1A")
    # class legend (also used for field points in C)
    xg = 150.5 if PT <= 9 else 142.5
    cv.text(xg, yh, "Crop Classes (ACI Code)", size="head", bold=True)
    for k, (_, name, code, col) in enumerate(CLASSES):
        yy = ty + 0.6 + k * 4.9 * S_
        cv.rect(xg, yy, 3.6, 3.0, fc=col, ec="none", z=4)
        t = cv.text(xg + 5.0, yy + 2.75, name, size="body", src="brief 1A classes")
        cv.text(text_x1(cv, t) + 1.0, yy + 2.75, code, size="body", color=MUTED, src="brief 1A codes")
    cv.line(3, YB - 7.0, W_MM - 3, YB - 7.0, color="#D0D0D0", lw=0.4)


# --------------------------------------------------------------------------
def split_raster(A):
    land, (W, E, S, N) = A["pei_land"], A["pei_extent"]
    h, w = land.shape
    res = (E - W) / w
    zone = np.zeros((h, w), np.int8)             # 0 none, 1 buffer, 2 train, 3 val, 4 test
    for code, key in [(1, "buffer"), (2, "training"), (3, "validation"), (4, "test")]:
        for x0, y0, x1, y1 in A[f"fp_{key}"]:
            c0, c1 = int(round((x0 - W) / res)), int(round((x1 - W) / res))
            r0, r1 = int(round((N - y1) / res)), int(round((N - y0) / res))
            sub = zone[max(r0, 0):r1, max(c0, 0):c1]
            np.maximum(sub, code, out=sub)
    # v3: land pixels covered by no patch (thin gaps between patch rows/columns) take the most common zone of their
    # column, or of the nearest column that has one, so the split reads as continuous west-to-east zones
    col_zone = np.zeros(w, np.int8)
    for c in range(w):
        z = zone[:, c][land[:, c] & (zone[:, c] > 0)]
        if z.size: col_zone[c] = np.bincount(z).argmax()
    have = np.flatnonzero(col_zone)
    if have.size:
        near = have[np.abs(np.arange(w)[:, None] - have[None, :]).argmin(1)]
        col_zone = col_zone[near]
    gap = land & (zone == 0)
    zone[gap] = np.broadcast_to(col_zone, zone.shape)[gap]
    gray = A["pei_rgb"].astype(float) @ np.array([0.299, 0.587, 0.114])
    gray = 0.35 + 0.65 * (gray / 255.0)
    cols = {0: SPLIT["none"], 1: SPLIT["buffer"], 2: SPLIT["training"], 3: SPLIT["validation"], 4: SPLIT["test"]}
    out = np.ones((h, w, 3))
    for code, c in cols.items():
        m = land & (zone == code)
        tint = hex2rgb(c) / 255.0
        a = TINT_ALPHA if code else 0.45
        out[m] = (1 - a) * gray[m, None] + a * tint
    return out, zone


def panel_b(cv, A, lanes_top, lanes_bottom):
    y0 = YB
    panel_head(cv, y0, "B", "Training on PEI Only", None)
    W, E, S, N = A["pei_extent"]
    mx, mw = 3.0, 74.0
    mh = mw * (N - S) / (E - W)
    my = lanes_top + max(0.0, (lanes_bottom - lanes_top - mh - 9.0) / 2)   # map + key centred on the lanes
    m_per_mm = (E - W) / mw
    img, zone = split_raster(A)
    a = cv.axes(mx, my, mw, mh, z=2)
    a.imshow(img, extent=(W, E, S, N), interpolation="antialiased")
    a.set_xlim(W, E); a.set_ylim(S, N); a.axis("off")
    # sample patch from panel A
    b = A["sample_bounds"]
    a.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fc="none", ec="black", lw=0.8, zorder=5))
    sx, sy = SAMPLE_LABEL
    a.annotate("", xy=(b[2], b[3]), xytext=(sx - 1200, sy - 1500),
               arrowprops=dict(arrowstyle="-", lw=0.45, color=INK, shrinkA=0, shrinkB=0), zorder=6)
    cv.text(sx, sy, "patch in A", size="small", italic=True, ax=a, va="center", halo=True)
    # split labels with counts (second line one 9 pt line below the first)
    for key, n, name in [("training", F["n_train"], "Training"), ("validation", F["n_val"], "Validation"),
                         ("test", F["n_test"], "Test")]:
        x, y = PEI_LABELS[key]
        col = SPLIT[key] if key != "validation" else "#3E78AE"
        cv.text(x, y, f"{name}", size="body", bold=True, color=col, ha="center", ax=a, halo=True, src="brief 1B")
        cv.text(x, y - LINE * m_per_mm, f"{n} patches", size="body", color=col, ha="center", ax=a, halo=True,
                src="brief 1B counts")
    # W -> E cue and buffer key, on one line under the map
    yl = my + mh + 8.6                                # below the "Test / 111 patches" label
    cv.arrow(mx + 1, yl - 1.1, mx + 11, yl - 1.1, color=MUTED, lw=0.5, head=2.4)
    t = cv.text(mx + 12.2, yl, "west to east", size="small", color=MUTED, italic=True)
    lx = text_x1(cv, t) + 4.0
    cv.rect(lx, yl - 2.8, 3.4, 3.0, fc=SPLIT["buffer"], ec="none", z=4)
    cv.text(lx + 4.6, yl, f"removed ({F['buffer_km']} km buffers)", size="small", color=MUTED, src="brief 1B")
    # data flow: patches -> models
    cv.arrow(mx + mw + 0.6, my + mh / 2, LANE_X0 - 0.8, my + mh / 2, color=ACCENT["B"], lw=0.8)
    return my + mh


def stack_glyph(cv, x, y, A, kind):
    """Tiny real-data glyphs: 4-date S2 stack, single 24 Jul composite, or AlphaEarth."""
    s, o = 3.6, 0.6
    if kind == "s2x4":
        for k in range(4):
            cv.image(x + k * o, y + (3 - k) * o, s, s, A["s2_rgb"][k], lw=0.3, z=3 + k)
    elif kind == "s2x1":
        cv.image(x + 0.9, y + 0.9, s, s, A["s2_rgb"][2], lw=0.3, z=3)
    else:
        for k in range(3):
            cv.image(x + k * o, y + (2 - k) * o + 0.3, s, s, A["ae_pc"], lw=0.3, z=3 + k)


def chip(cv, x, y, label, w=None, dashed=False, fc="white", ec="#7A7A7A", bold=False, h=CHIP_H, src="brief 1B"):
    t = cv.text(x + 1.2, y + h / 2 + 0.05, label, size="body", va="center_baseline", bold=bold, src=src, z=9)
    ww = w or (text_x1(cv, t) - x + 1.2)
    cv.rect(x, y, ww, h, fc=fc, ec=ec, lw=0.45, ls=(0, (2.2, 1.2)) if dashed else "-", r=0.6, z=7)
    return x + ww


def note(cv, x, y, s, src="brief 1B"):
    return cv.text(x, y, s, size="small", color=MUTED, va="center_baseline", src=src)


LANE_X0, LANE_X1 = 82.0, W_MM - 3.0
LANE_GAP = 1.6


def lane_box(cv, y, h, tier, desc, fill, ec="#C9D3DE", dashed=False, tcol=None):
    """One lane: header line 'Tier n  description', chip rows below it."""
    cv.rect(LANE_X0, y, LANE_X1 - LANE_X0, h, fc=fill, ec=ec, lw=0.45, r=0.8, z=1, bg=True,
            ls=(0, (2, 1.5)) if dashed else "-")
    t = cv.text(LANE_X0 + 1.6, y + 4.0, tier, size="body", bold=True, color=tcol or ACCENT["B"], src="brief 1B tiers")
    cv.text(text_x1(cv, t) + 2.0, y + 4.0, desc, size="small", color=MUTED, src="brief 1B tiers")


def panel_b_lanes(cv, A):
    gx, cx = LANE_X0 + 1.8, LANE_X0 + 10.6          # glyph x, first chip x
    arr = dict(color="#6E6E6E", lw=0.5, head=2.2)
    R1 = 5.6                                        # first chip row offset inside a lane
    RS = 6.0                                        # row step

    def row(y, kind):
        stack_glyph(cv, gx, y - 0.4, A, kind)
        cv.arrow(gx + 5.8, y + CHIP_H / 2, cx - 0.6, y + CHIP_H / 2, **arr)

    # Tier 1
    y = YB + 3.0; h = R1 + CHIP_H + 4.4
    lane_box(cv, y, h, "Tier 1", "Classical, per pixel", "#F4F6F9")
    r = y + R1 + 0.6
    row(r, "s2x4")
    e = chip(cv, cx, r, "RF")
    e = chip(cv, e + 1.4, r, "XGBoost")
    note(cv, e + 2.4, r + 0.6, f"{F['trees']} trees; {F['feats']} features")
    note(cv, e + 2.4, r + 0.6 + LINE, f"{F['px_per_class']} px per class per seed")
    # Tier 2
    y = y + h + LANE_GAP; h = R1 + CHIP_H + 1.8
    lane_box(cv, y, h, "Tier 2", "Conventional, per patch", "#F4F6F9")
    r = y + R1
    row(r, "s2x4")
    e = chip(cv, cx, r, "U-Net")
    e = chip(cv, e + 1.4, r, "SegFormer")
    # Tier 3
    y = y + h + LANE_GAP; h = R1 + 2 * RS + CHIP_H + 1.8
    lane_box(cv, y, h, "Tier 3", "Foundation models", "#EAF0F6")
    r = y + R1
    row(r, "s2x4")
    e = chip(cv, cx, r, "Prithvi-EO-2.0", bold=True, ec=ACCENT["B"])
    e = chip(cv, e + 1.4, r, "frozen")
    e = chip(cv, e + 1.4, r, "fine-tuned")
    note(cv, e + 2.4, r + CHIP_H / 2 + 0.05, f"{F['chans']} channels")
    r += RS
    row(r, "s2x1")
    e = chip(cv, cx, r, "TerraMind", bold=True, ec=ACCENT["B"])
    note(cv, e + 2.4, r + CHIP_H / 2 + 0.05, "1 composite")
    r += RS
    row(r, "ae")
    e = chip(cv, cx, r, "AlphaEarth", bold=True, ec=ACCENT["B"])
    cv.arrow(e + 0.6, r + CHIP_H / 2, e + 3.6, r + CHIP_H / 2, **arr)
    e = chip(cv, e + 4.2, r, "RF")
    e = chip(cv, e + 1.4, r, "XGBoost")
    e = chip(cv, e + 1.4, r, "U-Net")
    note(cv, e + 2.4, r + CHIP_H / 2 + 0.05, "heads")
    # Controls
    y = y + h + LANE_GAP; h = R1 + CHIP_H + 1.8
    lane_box(cv, y, h, "Controls", "no satellite pretraining", "#FAFAFA", ec="#C9D3DE", dashed=True, tcol=MUTED)
    r = y + R1
    row(r, "s2x4")
    e = chip(cv, cx, r, "U-Net", dashed=True)
    t = note(cv, e + 2.0, r + CHIP_H / 2 + 0.05, f"{F['chans']} channels")
    gx2 = text_x1(cv, t) + 6.0
    stack_glyph(cv, gx2, r - 0.4, A, "s2x1")
    cv.arrow(gx2 + 5.8, r + CHIP_H / 2, gx2 + 8.6, r + CHIP_H / 2, **arr)
    e = chip(cv, gx2 + 9.2, r, "U-Net", dashed=True)
    note(cv, e + 2.0, r + CHIP_H / 2 + 0.05, "1 composite")
    return y + h


# --------------------------------------------------------------------------
def draw_points(a, P, ms=1.5, lw=0.0):
    order = np.argsort(-np.bincount(P[:, 2].astype(int), minlength=5)[P[:, 2].astype(int)])
    P = P[order]                                     # common classes first, rare on top
    cols = [CLASSES[int(c)][3] for c in P[:, 2]]
    a.scatter(P[:, 0], P[:, 1], s=ms, c=cols, lw=0.15, edgecolors="white", zorder=5)


def thumb_stretch(img):
    x = img.astype(float)
    lo, hi = np.percentile(x, [2, 98])
    return (np.clip((x - lo) / (hi - lo), 0, 1) ** 0.9 * 255).astype(np.uint8)


def panel_c(cv, A, lanes_bottom):
    y0 = YC
    panel_head(cv, y0, "C", "Zero-shot Transfer and Evaluation", None)
    # weights flow from B into every site
    ax_x, line_y = 180.0, y0 + 3.4
    cv.arrow(ax_x, lanes_bottom + 0.6, ax_x, line_y, color=ACCENT["C"], lw=1.3, head=3.4)
    cv.text(ax_x - 2.0, y0, "PEI-trained Weights, Applied Unchanged (No Retraining)", size="body",
            italic=True, bold=True, color=ACCENT["C"], ha="right")
    tw, gapw = (13.6, 0.9) if PT <= 9 else (12.8, 0.9)
    cards = dict(PEI=44.0, NB=79.5, ON=110.0) if PT <= 9 else dict(PEI=44.0, NB=79.0, ON=107.5)
    xs_drop = (cards["PEI"] + 14.0, cards["NB"] + tw + gapw / 2, cards["ON"] + tw + gapw / 2)
    cv.line(xs_drop[0], line_y, ax_x + 0.65, line_y, color=ACCENT["C"], lw=1.3)
    for x in xs_drop:
        cv.arrow(x, line_y, x, line_y + 2.4, color=ACCENT["C"], lw=0.8, head=2.2)
    ytitle, yimg = y0 + 9.6, y0 + 11.6
    # locator (EPSG:3979, Fig. 1 exports)
    lx, ly, lw_ = 3.0, y0 + 6.0, 38.0
    ext = A["loc_extent"]
    lh = lw_ * (ext[3] - ext[2]) / (ext[1] - ext[0])
    a = cv.axes(lx, ly, lw_, lh, z=2)
    base = A["loc_rgb"].astype(float) / 255.0
    a.imshow(0.35 * base + 0.65, extent=ext, interpolation="antialiased", aspect="auto")
    xy, ln = A["adm_xy"], A["adm_len"]
    st = 0
    for n, name in zip(ln, A["adm_name"]):
        ring = xy[st:st + n]; st += n
        pei = str(name).startswith("Prince Edward")
        a.fill(ring[:, 0], ring[:, 1], fc=SPLIT["training"] if pei else "none",
               ec=SPLIT["training"] if pei else "#FFFFFF", lw=0.4, zorder=3)
    for k in ("NB_A", "NB_B", "ON_A", "ON_B"):
        p = A[f"winpoly_{k}"]
        a.fill(p[:, 0], p[:, 1], fc="none", ec=ACCENT["C"], lw=0.8, zorder=4)
    pei_c = (2370000, 330000)
    for tgt, rad in [((2262000, 262000), -0.6), ((1250000, -318000), 0.28)]:
        a.add_patch(FancyArrowPatch(pei_c, tgt, connectionstyle=f"arc3,rad={rad}",
                                    arrowstyle="-|>,head_length=0.32,head_width=0.16", mutation_scale=10,
                                    color=ACCENT["C"], lw=0.75, zorder=5, shrinkA=3, shrinkB=3))
    for s, xyf, ha, va in [("PEI", (0.71, 0.95), "right", "top"), ("NB", (0.71, 0.50), "center", "center"),
                           ("ON", (0.13, 0.08), "left", "bottom")]:
        cv.text(*xyf, s, size="small", bold=True, ax=a, ha=ha, va=va, halo=True, transform=a.transAxes)
    a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])

    # PEI card
    W, E, S, N = A["pei_extent"]
    px, pw = cards["PEI"], 31.0
    ph = pw * (N - S) / (E - W)
    cv.text(px, ytitle, "PEI, In-region Check", size="body", bold=True)
    img, zone = split_raster(A)
    gray = img.mean(-1, keepdims=True)
    land = A["pei_land"][..., None]
    test = (zone == 4)[..., None] & land
    base = np.where(land, 0.62 + 0.33 * gray, 1.0)
    base = np.where(test, 0.45 * base + 0.55 * hex2rgb(SPLIT["test"]) / 255, base)
    a = cv.axes(px, yimg + 1.0, pw, ph, z=2)
    a.imshow(base, extent=(W, E, S, N), interpolation="antialiased")
    a.axis("off")
    draw_points(a, A["pts_PEI_3979"], ms=1.1)
    a.set_xlim(W, E); a.set_ylim(S, N)
    bottoms = [yimg + 1.0 + ph]

    def card(x, region, title):
        cv.text(x, ytitle, title, size="body", bold=True)
        th = tw
        for j, k in enumerate(("A", "B")):
            w, s, e, nn = A[f"winbox_{region}_{k}"]
            th = tw * (nn - s) / ((e - w) * np.cos(np.deg2rad((nn + s) / 2)))
            ax = cv.image(x + j * (tw + gapw), yimg, tw, th, thumb_stretch(A[f"win_{region}_{k}"]),
                          frame=ACCENT["C"], lw=0.8, extent=(w, e, s, nn))
            P = A[f"pts_{region}"]
            inside = (P[:, 0] >= w) & (P[:, 0] <= e) & (P[:, 1] >= s) & (P[:, 1] <= nn)
            draw_points(ax, P[inside], ms=1.4)
            ax.set_xlim(w, e); ax.set_ylim(s, nn)
            cv.text(0.05, 0.95, f"{region}_{k}", size="small", bold=True, ax=ax, transform=ax.transAxes,
                    va="top", halo=True, src="brief 1C windows")
        bottoms.append(yimg + th)
        return x + 2 * tw + gapw, yimg + th / 2

    card(cards["NB"], "NB", "New Brunswick")
    xr, ym = card(cards["ON"], "ON", "Ontario")
    # counts on one common baseline under the cards
    yt = max(bottoms) + 4.4
    for x, n in [(cards["PEI"], F["n_test"]), (cards["NB"], F["n_nb"]), (cards["ON"], F["n_on"])]:
        cv.text(x, yt, f"{n} test patches", size="small", color=MUTED, src="brief 1B counts")

    # evaluation box: all sites feed the same metrics
    ex, ey = (143.0 if PT <= 9 else 137.0), y0 + 6.0
    ew = W_MM - 3.0 - ex
    lines = [(f"Same Metrics for", "head", ACCENT["C"], True),
             (f"All {F['n_models']} Models", "head", ACCENT["C"], True),
             ("Macro F1 over classes present", "body", INK, False),
             (f"windows: ≥ {F['min_px']} px per class", "small", MUTED, False),
             (f"field points: ≥ {F['min_pts']} per class", "small", MUTED, False),
             ("Overall accuracy (OA)", "body", INK, False),
             ("Mean ± SD over 3 seeds", "body", INK, False)]
    steps = [LINE, LINE + 1.4, LINE, LINE, LINE + 0.8, LINE, 0]
    yy = ey + 4.6
    for (s, sz, c, bold), d in zip(lines, steps):
        cv.text(ex + 1.6, yy, s, size=sz, color=c, bold=bold, src="brief 1C metrics" if not bold else "brief 1B")
        yy += d
    eh = yy - ey + 2.6
    cv.rect(ex, ey, ew, eh, fc="#FBF4F4", ec=ACCENT["C"], lw=0.6, r=0.8, z=1, bg=True)
    cv.arrow(xr + 0.6, ym, ex - 0.2, ym, color=ACCENT["C"], lw=0.8, head=2.4)
    global C_BOX
    C_BOX = (ex, ey, ew, eh)
    return max(ey + eh, yt + 1.5, ly + lh)

# --------------------------------------------------------------------------
#   1,000 bootstrap resamples (notebooks/v5_final_runs/v5.py N_BOOT; patches for windows, points for field points)
#   label scarcity 10, 25, 50% of training patches x seeds 42-44, 8 models = Tier 3 + 2 controls (v5.py)
#   maps: 12 models x 4 windows, seed-42 weights (notebooks/v6_prediction_maps, identical to v5)
#   leakage: RF 300 trees on 32 S2 features vs 64 AlphaEarth bands, field points where ACI != survey crop,
#            paired exact McNemar test (analysis/label_leakage)
#   shift: centroid offset and class-structure loss vs recall drop, Spearman rho (analysis/shift_vs_drop)
MOD = [("Prediction Maps", "#1B7F79"), ("Uncertainty", "#B5651D"), ("Domain Shift", "#6A4C93"),
       ("Label Scarcity", "#3A7D44"), ("Leakage Check", "#3D5A80")]
D_FACTS = dict(n_boot="1,000", maps_models=12, maps_windows=4, maps_seed=42, scarcity_models=8,
               leak_s2=32, leak_ae=64)


def tint(c, a):
    return tuple((1 - a) + a * hex2rgb(c) / 255.0)


def module_box(cv, x, y, w, h, k):
    title, col = MOD[k]
    hh = CHIP_H + 0.8
    cv.rect(x, y, w, h, fc=tint(col, 0.07), ec=col, lw=0.55, r=0.9, z=1, bg=True)
    cv.rect(x, y, w, hh, fc=col, ec=col, lw=0.55, r=0.9, z=1.2, bg=True)
    cv.rect(x, y + hh / 2, w, hh / 2, fc=col, ec="none", lw=0, z=1.3, bg=True)
    cx, cy, rr = x + 1.2 + 1.75 * S_, y + hh / 2, 1.75 * S_
    cv.ax.add_patch(matplotlib.patches.Ellipse((cx, cy), 2 * rr, 2 * rr, fc="white", ec="none", zorder=7))
    cv.text(cx, cy + 0.05, str(k + 1), bold=True, color=col, ha="center", va="center_baseline", src="panel D number")
    cv.text(cx + rr + 1.3, cy + 0.05, title, bold=True, color="white", va="center_baseline", src="panel D title", z=9)
    return y + hh


def label_rgba(lab, empty=(1, 1, 1)):
    out = np.ones(lab.shape + (3,))
    out[:] = empty
    for i, _, _, c in CLASSES:
        out[lab == i] = hex2rgb(c) / 255.0
    return out


def mod_maps(cv, x, y, w, h, D):
    col = MOD[0][1]
    off = 1.0                                                            # offset between stacked maps
    ts = (w - 3.2 - 4.6 - 2 * off) / 2
    lx, by = x + 1.6, y + 2.2
    empty = (0.94, 0.94, 0.94)
    ty = by + off                                                        # ACI tile aligned with the front map
    cv.image(lx, ty, ts, ts, label_rgba(D["ref"], empty), frame="#6E6E6E")
    sx = lx + ts + 4.6
    for k, m in enumerate(D["stack"]):                                   # two other models behind the front map
        o = (2 - k) * off
        cv.image(sx + o, by + 2 * off - o, ts, ts, label_rgba(m, empty), frame="#9A9A9A", lw=0.3, z=2 + k)
    cv.image(sx, ty + off, ts, ts, label_rgba(D["pred"], empty), frame=col, lw=0.6, z=5)
    cv.text(lx + ts + 2.3, ty + ts / 2 + 1.0, "vs", italic=True, color=MUTED, ha="center", va="center_baseline")
    yl = ty + off + ts + LINE
    cv.text(lx + ts / 2, yl, "ACI", bold=True, ha="center", src="panel D maps")
    cv.text(sx + ts / 2, yl, f"{D_FACTS['maps_models']} Models", bold=True, ha="center", src="panel D maps")
    cv.text(x + w / 2, yl + LINE + 0.6, f"{D_FACTS['maps_windows']} windows; seed {D_FACTS['maps_seed']}",
            color=MUTED, ha="center", src="panel D maps")


def mod_uncert(cv, x, y, w, h):
    col = MOD[1][1]
    rng = np.random.default_rng(3)
    shades = [tint(col, a) for a in (0.95, 0.72, 0.5, 0.3, 0.14)]
    s, g = 1.9 * S_, 0.32
    bx, by = x + 1.8, y + 3.2
    rows = 3
    for r in range(rows):
        idx = np.arange(5) if r == 0 else rng.integers(0, 5, 5)
        yy = by + r * (s + g) + (0.8 if r else 0)
        for c, k in enumerate(idx):
            cv.rect(bx + c * (s + g), yy, s, s, fc=shades[k], ec="white", lw=0.3, z=4)
    gw = 5 * (s + g)
    gh = rows * (s + g) + 0.8
    ax0 = bx + gw + 4.2
    cv.arrow(bx + gw + 0.6, by + gh / 2, ax0 - 0.8, by + gh / 2, color=col, lw=0.6, head=2.2)
    aw, ah = x + w - 1.8 - ax0, gh + 0.6
    a = cv.axes(ax0, by - 0.6, aw, ah, z=3)
    v = np.random.default_rng(7).normal(0, 1, 6000)                     # schematic distribution, not data
    lo, hi = np.percentile(v, [2.5, 97.5])
    n, e = np.histogram(v, bins=22, range=(-3.2, 3.2))
    for k in range(len(n)):
        c = col if lo <= (e[k] + e[k + 1]) / 2 <= hi else "#C9C9C9"
        a.bar(e[k], n[k], width=e[1] - e[0], align="edge", color=c, ec="white", lw=0.2, alpha=0.85)
    a.axvline(lo, color=INK, lw=0.5); a.axvline(hi, color=INK, lw=0.5)
    a.set_xlim(-3.4, 3.4); a.set_ylim(0, n.max() * 1.05)
    for sp in ("top", "right", "left"):
        a.spines[sp].set_visible(False)
    a.patch.set_alpha(0)
    yt = by - 0.6 + ah + LINE
    cv.text(ax0 + aw / 2, yt, "95% CI", bold=True, ha="center", src="panel D uncertainty")
    cv.text(bx + gw / 2, yt, f"{D_FACTS['n_boot']}×", color=MUTED, ha="center", src="panel D uncertainty")
    # rank agreement of the two references (windows vs field points)
    sy = yt + LINE + 1.0
    c1, c2 = x + 8.0, x + w - 8.0
    cv.text(c1, sy, "Windows", bold=True, ha="center", src="panel D uncertainty")
    cv.text(c2, sy, "Points", bold=True, ha="center", src="panel D uncertainty")
    cv.text((c1 + c2) / 2, sy, "ρ", italic=True, ha="center", color=col, src="panel D uncertainty")
    top = sy + 1.8
    step = (y + h - 2.0 - top) / 3
    order = [0, 2, 1, 3]
    for r in range(4):
        y1, y2 = top + r * step, top + order[r] * step
        cv.line(c1, y1, c2, y2, color=col if order[r] == r else tint(col, 0.55), lw=0.7, z=4)
        for xx, yy in ((c1, y1), (c2, y2)):
            cv.ax.plot(xx, yy, "o", ms=2.0, mfc="white", mec=col, mew=0.6, zorder=5)


def mod_shift(cv, x, y, w, h):
    col = MOD[2][1]
    gx, gy, gw, gh = x + 1.6, y + 1.6, w - 3.2, 12.6 * S_
    a = cv.axes(gx, gy, gw, gh, z=3)
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 5.2); a.patch.set_alpha(0)
    E = matplotlib.patches.Ellipse
    pei = {0: (1.4, 3.6), 1: (3.3, 1.3), 2: (5.0, 3.9), 3: (6.6, 1.5), 4: (8.4, 3.7)}
    for c, (px, py) in pei.items():
        colc = CLASSES[c][3]
        a.add_patch(E((px, py), 2.3, 1.45, angle=20, fc=colc, ec="none", alpha=0.42, zorder=2))
        a.plot(px, py, "o", ms=2.6, mfc=colc, mec="white", mew=0.5, zorder=6)
    # target wheat: far from PEI wheat and nearer to PEI barley (structure lost)
    tw_ = (6.0, 2.85)
    a.add_patch(E(tw_, 2.0, 1.25, angle=-15, fc="none", ec=CLASSES[4][3], lw=0.9, ls=(0, (2.2, 1.2)), zorder=4))
    a.plot(*tw_, "o", ms=2.6, mfc="white", mec=CLASSES[4][3], mew=0.9, zorder=6)
    a.annotate("", xy=tw_, xytext=pei[4], arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
               color=INK, lw=0.7, shrinkA=2.2, shrinkB=2.2), zorder=7)
    a.plot([tw_[0], pei[2][0]], [tw_[1], pei[2][1]], ls=(0, (1, 1)), color=col, lw=0.8, zorder=5)
    yl = gy + gh + LINE - 0.4
    cv.rect(gx, yl - 2.6, 3.2, 2.6, fc=tint(CLASSES[4][3], 0.55), ec="none", z=4)
    t = cv.text(gx + 4.2, yl, "PEI", src="panel D shift")
    x2 = text_x1(cv, t) + 3.0
    cv.rect(x2, yl - 2.6, 3.2, 2.6, fc="none", ec=CLASSES[4][3], lw=0.7, ls=(0, (2, 1)), z=4)
    cv.text(x2 + 4.2, yl, "Target", src="panel D shift")
    y3 = yl + LINE + 1.2
    t = cv.text(gx, y3, "Offset", bold=True, src="panel D shift")            # black arrow in the glyph
    cv.text(text_x1(cv, t) + 3.0, y3, "Structure", bold=True, color=col, src="panel D shift")  # purple dotted line
    cv.text(gx, y3 + LINE + 0.6, "vs recall drop (ρ)", color=MUTED, src="panel D shift")


def mod_scarcity(cv, x, y, w, h, A):
    import random
    col = MOD[3][1]
    W_, E_, S, N = A["pei_extent"]
    mw = 17.5 * S_
    mh = mw * (N - S) / (E_ - W_)
    gap = (h - 2.6 - 3 * mh - LINE - 2.6) / 3
    land = A["pei_land"]
    base = np.ones(land.shape + (4,)); base[..., :3] = 0.86; base[..., 3] = land * 1.0
    fps = A["fp_training"]
    for r, frac in enumerate((0.10, 0.25, 0.50)):
        yy = y + 2.0 + r * (mh + gap)
        a = cv.axes(x + 1.8, yy, mw, mh, z=3)
        a.imshow(base, extent=(W_, E_, S, N), interpolation="antialiased")
        k = max(8, int(frac * len(fps)))
        pick = random.Random(42).sample(range(len(fps)), k)
        for j in pick:
            x0, y0, x1, y1 = fps[j]
            a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=col, ec="white", lw=0.12, alpha=0.75, zorder=3))
        a.set_xlim(W_, E_); a.set_ylim(S, N); a.axis("off")
        cv.text(x + 1.8 + mw + 2.0, yy + mh / 2, f"{int(frac * 100)}%", bold=True, color=col, va="center_baseline",
                src="panel D scarcity")
    cv.text(x + 1.8, y + h - 2.6, f"× 3 seeds; {D_FACTS['scarcity_models']} models", color=MUTED, src="panel D scarcity")


def mod_leak(cv, x, y, w, h, A):
    col = MOD[4][1]
    arr = dict(color="#6E6E6E", lw=0.5, head=2.0)
    r1 = y + 2.4
    gx1, gx2 = x + 1.8, x + w / 2 + 0.8
    stack_glyph(cv, gx1, r1 - 0.4, A, "s2x4")
    e1 = chip(cv, gx1 + 6.2, r1, "RF", src="panel D leakage")
    stack_glyph(cv, gx2, r1 - 0.4, A, "ae")
    e2 = chip(cv, gx2 + 6.2, r1, "RF", src="panel D leakage")
    yf = r1 + CHIP_H + LINE
    cv.text(x + w / 2, yf, f"{D_FACTS['leak_s2']} vs {D_FACTS['leak_ae']} features", color=MUTED, ha="center",
            src="panel D leakage")
    # both classifiers scored at the field points where ACI and the survey disagree
    rr = 1.7 * S_
    mx, pc_y = x + w / 2, yf + 2.4 + rr
    for xs_ in ((gx1 + e1) / 2, (gx2 + e2) / 2):
        cv.arrow(xs_, yf + 1.2, mx + (-0.9 if xs_ < mx else 0.9), pc_y - rr - 0.2,
                 conn=f"arc3,rad={0.2 if xs_ < mx else -0.2}", **arr)
    Wg = matplotlib.patches.Wedge
    cv.ax.add_patch(Wg((mx, pc_y), rr, 90, 270, fc=CLASSES[4][3], ec="white", lw=0.4, zorder=7))
    cv.ax.add_patch(Wg((mx, pc_y), rr, -90, 90, fc=CLASSES[2][3], ec="white", lw=0.4, zorder=7))
    yt = pc_y + rr + LINE
    cv.text(mx, yt, "ACI ≠ Survey Crop", bold=True, ha="center", src="panel D leakage")
    r3 = yt + 2.6
    t = cv.text(0, 0, "McNemar Test", bold=True, src="panel D leakage")
    tw = text_x1(cv, t); t.remove(); LABELS.pop()
    chip(cv, mx - (tw + 2.4) / 2, r3, "McNemar Test", bold=True, ec=col, src="panel D leakage")


def panel_d(cv, A, D, y_top, c_box):
    y0 = y_top
    panel_head(cv, y0, "D", "Maps, Uncertainty and Diagnostics", None)
    n, gap = len(MOD), 2.6
    x0, x1 = 3.0, W_MM - 3.0
    w = (x1 - x0 - (n - 1) * gap) / n
    my = y0 + 7.2
    mh = 34.5 * S_
    centres = [x0 + k * (w + gap) + w / 2 for k in range(n)]
    # every module receives the predictions of all models, as C's weights feed every site
    line_y = y0 + 3.4
    ex, ey, ew, eh = c_box
    xs = ex + ew / 2
    cv.line(xs, ey + eh, xs, line_y, color=ACCENT["D"], lw=1.1)
    cv.line(centres[0] - 0.55, line_y, centres[-1] + 0.55, line_y, color=ACCENT["D"], lw=1.1)
    for c in centres:
        cv.arrow(c, line_y, c, my - 0.3, color=ACCENT["D"], lw=0.8, head=2.2)
    bodies = []
    for k in range(n):
        x = x0 + k * (w + gap)
        by = module_box(cv, x, my, w, mh, k)
        bodies.append((x, by, w, my + mh - by))
    mod_maps(cv, *bodies[0], D)
    mod_uncert(cv, *bodies[1])
    mod_shift(cv, *bodies[2])
    mod_scarcity(cv, *bodies[3], A)
    mod_leak(cv, *bodies[4], A)
    return my + mh


# --------------------------------------------------------------------------
def prepare(A):
    """Small derived arrays: field points in EPSG:3979 for the PEI card, window boxes."""
    A = dict(A)
    meta = json.loads((ASSETS / "fig3_assets.json").read_text())
    A["sample_bounds"] = meta["sample"]["bounds_epsg3979"]
    try:
        from pyproj import Transformer
        tr = Transformer.from_crs(4326, 3979, always_xy=True)
        P = A["pts_PEI"]
        x, y = tr.transform(P[:, 0], P[:, 1])
        A["pts_PEI_3979"] = np.c_[x, y, P[:, 2]]
    except ImportError as e:
        raise SystemExit("pyproj is needed to place PEI field points") from e
    wins = {"NB_A": (-65.55, 45.75, -64.85, 46.25), "NB_B": (-64.85, 45.75, -64.15, 46.25),
            "ON_A": (-80.40, 43.90, -79.70, 44.40), "ON_B": (-81.45, 44.15, -80.75, 44.65)}
    for k, v in wins.items():
        A[f"winbox_{k}"] = v
    return A, meta


def layout_check(cv):
    """Text boxes that overlap each other or leave the page (display units -> mm)."""
    cv.fig.canvas.draw()
    r = cv.fig.canvas.get_renderer()
    k = 25.4 / cv.fig.dpi
    boxes = []
    for a in cv.fig.axes:
        for t in a.texts:
            if t.get_text().strip() and t.get_color() != "white":
                b = t.get_window_extent(r)
                boxes.append((t.get_text(), b.x0 * k, b.y0 * k, b.x1 * k, b.y1 * k))
    over = [(p[0], q[0]) for i, p in enumerate(boxes) for q in boxes[i + 1:]
            if min(p[3], q[3]) - max(p[1], q[1]) > 0.15 and min(p[4], q[4]) - max(p[2], q[2]) > 0.15]
    out = [b[0] for b in boxes if b[1] < 0.5 or b[2] < 0.5 or b[3] > W_MM - 0.5 or b[4] > H_MM - 0.5]
    print(f"layout: {len(boxes)} text items, {len(over)} overlapping pairs, {len(out)} outside the page")
    for o in over:
        print("  overlap:", o)
    return {"n_text": len(boxes), "overlaps": over, "outside": out}


def build(D):
    global YC, LABELS
    LABELS.clear()
    A, meta = prepare(np.load(ASSETS / "fig3_assets.npz"))
    cv = Canvas()
    panel_a(cv, A)
    lanes_bottom = panel_b_lanes(cv, A)
    panel_b(cv, A, YB + 3.0, lanes_bottom)
    YC = lanes_bottom + 13.0                          # panel C follows the lanes
    cv.line(3, YC - 6.5, 176.0, YC - 7.0, color="#D0D0D0", lw=0.4)
    bottom_c = panel_c(cv, A, lanes_bottom)
    yd = bottom_c + 9.5
    cv.line(3, yd - 6.5, C_BOX[0] + C_BOX[2] / 2 - 4.0, yd - 6.5, color="#D0D0D0", lw=0.4)
    bottom = panel_d(cv, A, D, yd, C_BOX)
    return cv, meta, bottom


def main():
    global H_MM
    load_font()
    D = dict(np.load(ASSETS / "fig3_panel_d.npz"))
    cv, meta, bottom = build(D)                       # pass 1: find the content height
    plt.close(cv.fig)
    H_MM = round(bottom + 2.5, 1)
    cv, meta, bottom = build(D)                       # pass 2: final canvas
    print(f"{PT:g} pt: content bottom {bottom:.1f} mm, figure 190 x {H_MM} mm")
    OUT.mkdir(parents=True, exist_ok=True)
    layout = layout_check(cv)
    for ext in ("png", "pdf", "tif"):
        kw = dict(dpi=DPI, facecolor=PAPER)
        if ext == "tif":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        cv.fig.savefig(OUT / f"{STEM}.{ext}", **kw)
    (OUT / f"fig3_labels_v6_{int(PT)}pt.json").write_text(json.dumps(
        {"labels": LABELS, "facts": {k: list(v) if isinstance(v, tuple) else v for k, v in F.items()},
         "panel_d_facts": D_FACTS, "assets": meta, "layout": layout, "size_mm": [W_MM, H_MM]}, indent=1, ensure_ascii=False))
    print("saved", OUT / STEM)


if __name__ == "__main__":
    main()
