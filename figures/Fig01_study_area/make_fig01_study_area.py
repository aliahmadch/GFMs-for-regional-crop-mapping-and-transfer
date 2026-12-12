"""Fig. 1, study area and test windows.

Inputs: data/ (Fig. 1 base rasters and boundaries from gee/gee_fig1_basemaps.js; download them from the
repository Release into this folder). Output: out/Fig01_study_area.*
"""
import json
import os
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib import font_manager, patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrow, Patch, Polygon, Rectangle
from pyproj import Geod, Transformer
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as shp_transform

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"

# =============================== CONFIG ===============================
# Test windows [W, S, E, N] in degrees (WGS84) - copied from the GEE scripts.
WINDOWS = {
    "NB_A": (-65.55, 45.75, -64.85, 46.25),
    "NB_B": (-64.85, 45.75, -64.15, 46.25),
    "ON_A": (-80.40, 43.90, -79.70, 44.40),
    "ON_B": (-81.45, 44.15, -80.75, 44.65),
}

# Map projections. (a) Lambert conformal conic centred on the study area;
# (b) UTM 20N and (c) UTM 17N, both NAD83, so north is almost straight up.
CRS = {
    "a": "+proj=lcc +lat_1=44 +lat_2=47 +lat_0=45.5 +lon_0=-72 +datum=NAD83 +units=m +no_defs",
    "b": "EPSG:26920",
    "c": "EPSG:26917",
}
# Panel extents in projected metres: (xmin, xmax, ymin, ymax)
EXTENT = {
    "a": (-930e3, 900e3, -310e3, 400e3),
    "b": (282e3, 598e3, 5040e3, 5236e3),
    "c": (447e3, 625e3, 4842e3, 4962e3),
}
RASTER = {"a": "fig1_a_modis_2020.tif", "b": "fig1_b_s2_2020.tif", "c": "fig1_c_s2_2020.tif"}
RES = {"a": 1000, "b": 60, "c": 60}          # output pixel size after reprojection (m)

# Image look: percentile stretch per band, then gamma (<1 brightens mid-tones)
STRETCH = {"a": (1, 99.5, 0.85), "b": (0.5, 99.6, 0.9), "c": (0.5, 99.6, 0.9)}

# Colours and lines
WIN_COLOR = "#E0303F"
EXT_COLOR = "#141414"         # extent boxes of (b), (c) on the overview, with a white edge line
TRAIN_COLOR = "#FFC21A"       # gold: PEI training region
BORDER_COLOR = "white"
LW_WIN, LW_TRAIN, LW_BORDER = 1.3, 0.9, 0.5
HALO = [patheffects.withStroke(linewidth=1.8, foreground="black", alpha=0.75)]

# Fonts (Times New Roman throughout; Liberation Serif has identical metrics
# and is used only if Times New Roman is not installed on this machine)
FONT = "Times New Roman"
FS_TICK, FS_LABEL, FS_PANEL, FS_PLACE, FS_LEGEND = 10, 10, 10, 10, 10
WIN_HALO = [patheffects.withStroke(linewidth=2.2, foreground="white", alpha=0.9)]
LETTER_BOX = dict(boxstyle="round,pad=0.22,rounding_size=0.15", fc="white", ec="none", alpha=0.92)

FIG_W_MM = 190                # RSE double-column width
DPI = 600
GRATICULE = {"a": (5, 2), "b": (1, 0.5), "c": (0.5, 0.5)}   # (lon step, lat step), degrees
SCALEBAR_KM = {"a": 300, "b": 50, "c": 40}

# Place names: (text, lon, lat, style)  style: 'region' | 'water' | 'tag'
PLACES = {
    "a": [("ONTARIO", -79.6, 46.9, "region"), ("QUEBEC", -73.6, 47.2, "region"),
          ("NEW\nBRUNSWICK", -66.4, 47.05, "region"), ("NOVA SCOTIA", -62.9, 45.0, "region"),
          ("UNITED STATES", -75.2, 43.1, "region"), ("Atlantic Ocean", -64.6, 43.4, "water"),
          ("Lake Huron", -82.45, 44.75, "water"), ("Lake Ontario", -77.4, 43.6, "water"),
          ("Gulf of\nSt. Lawrence", -62.2, 48.25, "water")],
    "b": [("PEI", -63.15, 46.53, "tag"), ("New Brunswick", -65.10, 46.62, "region"),
          ("Nova Scotia", -63.6, 45.58, "region"), ("Northumberland Strait", -63.95, 46.08, "water")],
    "c": [("Georgian Bay", -80.25, 44.74, "water")],   # Lake Huron is named in (a)
}
# Ontario sits west of PEI, so it is the left zoom panel (b) and PEI + NB the right one (c);
# this keeps the zoom lines from crossing.
PANEL_TITLE = {"a": "(a)", "b": "(c)", "c": "(b)"}
# =====================================================================


def set_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    local = HERE.parent / "_style" / "fonts"
    if local.is_dir():
        for f in local.glob("*.tt[fc]"):
            font_manager.fontManager.addfont(str(f))
        names = {f.name for f in font_manager.fontManager.ttflist}
    family = FONT if FONT in names else "Liberation Serif"
    if family != FONT:
        warnings.warn(f"{FONT} not found; using {family} (same metrics). "
                      "Copy the Times New Roman .ttf files into ./fonts for the final render.")
    mpl.rcParams.update({"font.family": family, "font.size": FS_LABEL, "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6})
    return family


def load_rgb(key):
    """Reproject an 8-bit RGB GeoTIFF to the panel CRS and apply the stretch."""
    with rasterio.open(DATA / RASTER[key]) as src:
        x0, x1, y0, y1 = EXTENT[key]
        pad = 0.05 * (x1 - x0)
        w = int(np.ceil((x1 - x0 + 2 * pad) / RES[key]))
        h = int(np.ceil((y1 - y0 + 2 * pad) / RES[key]))
        dst_tr = rasterio.transform.from_origin(x0 - pad, y1 + pad, RES[key], RES[key])
        rgb = np.zeros((3, h, w), dtype=np.float32)
        for b in range(3):
            reproject(rasterio.band(src, b + 1), rgb[b], src_transform=src.transform, src_crs=src.crs,
                      dst_transform=dst_tr, dst_crs=CRS[key], resampling=Resampling.bilinear,
                      src_nodata=0, dst_nodata=np.nan)
        ext = (x0 - pad, x0 - pad + w * RES[key], y1 + pad - h * RES[key], y1 + pad)
    lo, hi, gamma = STRETCH[key]
    out = np.empty((h, w, 3), dtype=np.float32)
    for b in range(3):
        band = rgb[b]
        valid = np.isfinite(band) & (band > 0)
        p0, p1 = np.percentile(band[valid], [lo, hi])
        out[..., b] = np.clip((band - p0) / (p1 - p0), 0, 1) ** gamma
    out[~np.isfinite(out)] = 0
    return out, ext


def to_proj(key):
    return Transformer.from_crs("EPSG:4326", CRS[key], always_xy=True)


def project_geom(geom, key):
    t = to_proj(key)
    return shp_transform(lambda x, y, z=None: t.transform(x, y), geom)


def draw_geom(ax, geom, **kw):
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    for p in polys:
        if p.geom_type != "Polygon":
            continue
        ax.add_patch(Polygon(np.asarray(p.exterior.coords)[:, :2], closed=True, **kw))


def window_poly(key, bounds, n=40):
    """Window edges densified, so the rectangle is drawn exactly as on the ground."""
    w, s, e, nn = bounds
    lon = np.r_[np.linspace(w, e, n), np.full(n, e), np.linspace(e, w, n), np.full(n, w)]
    lat = np.r_[np.full(n, s), np.linspace(s, nn, n), np.full(n, nn), np.linspace(nn, s, n)]
    x, y = to_proj(key).transform(lon, lat)
    return np.c_[x, y]


def graticule(ax, key):
    """Graticule ticks on the frame (labels where meridians/parallels cross the edges)."""
    x0, x1, y0, y1 = EXTENT[key]
    inv = Transformer.from_crs(CRS[key], "EPSG:4326", always_xy=True)
    dlon, dlat = GRATICULE[key]
    xs = np.linspace(x0, x1, 2000)
    ys = np.linspace(y0, y1, 2000)
    lon_b, _ = inv.transform(xs, np.full_like(xs, y0))
    _, lat_l = inv.transform(np.full_like(ys, x0), ys)
    xt, xl = [], []
    for v in np.arange(np.ceil(lon_b.min() / dlon) * dlon, lon_b.max(), dlon):
        i = np.argmin(abs(lon_b - v))
        xt.append(xs[i]); xl.append(f"{abs(v):g}°W")
    yt, yl = [], []
    for v in np.arange(np.ceil(lat_l.min() / dlat) * dlat, lat_l.max(), dlat):
        i = np.argmin(abs(lat_l - v))
        yt.append(ys[i]); yl.append(f"{v:g}°N")
    ax.set_xticks(xt, xl); ax.set_yticks(yt, yl)
    ax.tick_params(labelsize=FS_TICK, length=2.5, width=0.5, pad=1.5, direction="out")
    for lab in ax.get_yticklabels():
        lab.set_rotation(90); lab.set_va("center")


def north_arrow(ax, key, xf=0.94, yf=0.80, size=0.11):
    """Arrow points to true north at its own location (accounts for grid convergence)."""
    x0, x1, y0, y1 = EXTENT[key]
    X, Y = x0 + xf * (x1 - x0), y0 + yf * (y1 - y0)
    inv = Transformer.from_crs(CRS[key], "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(X, Y)
    Xn, Yn = to_proj(key).transform(lon, lat + 0.05)
    ang = np.arctan2(Xn - X, Yn - Y)
    L = size * (y1 - y0)
    dx, dy = L * np.sin(ang), L * np.cos(ang)
    ax.add_patch(FancyArrow(X - dx / 2, Y - dy / 2, dx, dy, width=L * 0.06, head_width=L * 0.32,
                            head_length=L * 0.34, length_includes_head=True, color="white",
                            ec="black", lw=0.4, zorder=12))
    ax.text(X + dx / 2 + 0.02 * L * np.sin(ang), Y + dy / 2 + 0.06 * L, "N", ha="center", va="bottom",
            fontsize=FS_LABEL, fontweight="bold", color="white", path_effects=HALO, zorder=12)


def scale_bar(ax, key, xf=0.05, yf=0.07):
    """Length corrected for the projection's scale factor at the bar position."""
    x0, x1, y0, y1 = EXTENT[key]
    X, Y = x0 + xf * (x1 - x0), y0 + yf * (y1 - y0)
    inv = Transformer.from_crs(CRS[key], "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(X, Y)
    km = SCALEBAR_KM[key]
    geod = Geod(ellps="GRS80")
    lon2, lat2, _ = geod.fwd(lon, lat, 90, km * 1000)   # due east on the ellipsoid
    X2, Y2 = to_proj(key).transform(lon2, lat2)
    L = np.hypot(X2 - X, Y2 - Y)
    h = 0.018 * (y1 - y0)
    for i in range(2):
        ax.add_patch(Rectangle((X + i * L / 2, Y), L / 2, h, fc="white" if i == 0 else "black",
                               ec="white", lw=0.6, zorder=12))
    for frac, txt in [(0, "0"), (0.5, f"{km // 2:g}"), (1, f"{km:g}")]:
        ax.text(X + frac * L, Y + 1.8 * h, txt, ha="center", va="bottom", fontsize=FS_TICK,
                color="white", path_effects=HALO, zorder=12)
    ax.text(X + L + 0.012 * (x1 - x0), Y + h / 2, "km", ha="left", va="center", fontsize=FS_TICK,
            color="white", path_effects=HALO, zorder=12)


def place_labels(ax, key):
    for txt, lon, lat, style in PLACES.get(key, []):
        x, y = to_proj(key).transform(lon, lat)
        kw = dict(ha="center", va="center", color="white", path_effects=HALO, zorder=11, linespacing=0.9,
                  clip_on=True)
        if style == "water":
            kw.update(style="italic", fontsize=FS_PLACE, color="#D6ECFF")
        elif style == "tag":
            kw.update(fontsize=FS_LABEL, fontweight="bold", color=TRAIN_COLOR)
        else:
            kw.update(fontsize=FS_PLACE)
        ax.text(x, y, txt, **kw)


def panel_letter(ax, key):
    ax.text(0.012, 0.972, PANEL_TITLE[key], transform=ax.transAxes, ha="left", va="top",
            fontsize=FS_PANEL, fontweight="bold", color="black", bbox=LETTER_BOX, zorder=13)


def main():
    family = set_font()
    OUT.mkdir(exist_ok=True)
    adm = json.load(open(DATA / "fig1_adm.geojson"))
    feats = [(f["properties"].get("ADM1_NAME"), shape(f["geometry"])) for f in adm["features"]]
    pei = [g for n, g in feats if n.startswith("Prince Edward Island")][0]   # GAUL names are bilingual

    # ---- layout (all sizes in figure fractions from mm) ----
    W = FIG_W_MM / 25.4
    ml, mr, mt, mb, gap_h, gap_v = 9, 2, 2, 21, 12, 7          # mm (v6: mb 12->21 = space under the maps and the legend; gap_h 9->12 so 79.5°W and 45.5°N do not touch)
    ra = (EXTENT["a"][1] - EXTENT["a"][0]) / (EXTENT["a"][3] - EXTENT["a"][2])
    rb = (EXTENT["b"][1] - EXTENT["b"][0]) / (EXTENT["b"][3] - EXTENT["b"][2])
    rc = (EXTENT["c"][1] - EXTENT["c"][0]) / (EXTENT["c"][3] - EXTENT["c"][2])
    inner = FIG_W_MM - ml - mr
    ha = inner / ra
    hbc = (inner - gap_h) / (rb + rc)
    H_mm = mt + ha + gap_v + hbc + mb
    fig = plt.figure(figsize=(W, H_mm / 25.4))
    fx = lambda mm: mm / FIG_W_MM
    fy = lambda mm: mm / H_mm
    axes = {
        "a": fig.add_axes([fx(ml), fy(mb + hbc + gap_v), fx(inner), fy(ha)]),
        "c": fig.add_axes([fx(ml), fy(mb), fx(hbc * rc), fy(hbc)]),
        "b": fig.add_axes([fx(ml + hbc * rc + gap_h), fy(mb), fx(hbc * rb), fy(hbc)]),
    }

    for key, ax in axes.items():
        img, ext = load_rgb(key)
        ax.imshow(img, extent=ext, origin="upper", interpolation="lanczos", zorder=1)
        x0, x1, y0, y1 = EXTENT[key]
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        frame = box(x0, y0, x1, y1)
        # province / state borders
        for name, g in feats:
            gp = project_geom(g, key)
            if not gp.intersects(frame):
                continue
            draw_geom(ax, gp.intersection(frame.buffer(1e5)), fc="none", ec=BORDER_COLOR,
                      lw=LW_BORDER, ls="-", alpha=0.8, zorder=4)
        # training region
        draw_geom(ax, project_geom(pei, key), fc="none", ec=TRAIN_COLOR, lw=LW_TRAIN, zorder=6)
        # test windows
        for wname, bnd in WINDOWS.items():
            xy = window_poly(key, bnd)
            if not frame.intersects(shape({"type": "Polygon", "coordinates": [xy.tolist()]})):
                continue
            ax.add_patch(Polygon(xy, closed=True, fc="none", ec=WIN_COLOR, lw=LW_WIN if key != "a" else 0.8,
                                 zorder=7, path_effects=WIN_HALO if key != "a" else None))
            if key != "a":
                cx, cy = xy[:, 0].mean(), xy[:, 1].max()
                ax.text(cx, cy + 0.012 * (y1 - y0), wname.replace("_", " "), ha="center", va="bottom",
                        fontsize=FS_LABEL, fontweight="bold", color=WIN_COLOR,
                        path_effects=[patheffects.withStroke(linewidth=2.4, foreground="white")], zorder=9)
        place_labels(ax, key)
        graticule(ax, key)
        north_arrow(ax, key, *( (0.965, 0.70, 0.17) if key == "a" else (0.93, 0.74, 0.15)))
        scale_bar(ax, key)
        panel_letter(ax, key)
        for s in ax.spines.values():
            s.set_linewidth(0.6)

    # extent boxes of (b) and (c) on the overview, with zoom lines
    axa = axes["a"]
    for key in ("b", "c"):
        x0, x1, y0, y1 = EXTENT[key]
        corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        inv = Transformer.from_crs(CRS[key], "EPSG:4326", always_xy=True)
        lon, lat = inv.transform(*np.r_[corners, corners[:1]].T)
        # densify each side
        xs, ys = [], []
        for i in range(4):
            lo = np.linspace(corners[i], corners[i + 1 if i < 3 else 0], 30)
            ln, lt = inv.transform(lo[:, 0], lo[:, 1])
            px, py = to_proj("a").transform(ln, lt)
            xs += list(px); ys += list(py)
        axa.add_patch(Polygon(np.c_[xs, ys], closed=True, fc="none", ec=EXT_COLOR, lw=0.9, zorder=8,
                              path_effects=[patheffects.withStroke(linewidth=1.9, foreground="white", alpha=0.85)]))
        pa = np.c_[xs, ys]
        lab_xy = pa[np.argmax(pa[:, 1] - 0.3 * pa[:, 0])] if key == "b" else pa[np.argmax(pa[:, 1] + 0.3 * pa[:, 0])]
        axa.text(pa[:, 0].min(), pa[:, 1].max() + 18e3, PANEL_TITLE[key], ha="left", va="bottom", fontsize=FS_LABEL,
                 fontweight="bold", color="black", bbox=LETTER_BOX, zorder=9)
        # zoom lines: lower corners of the box -> upper corners of the panel
        axk = axes[key]
        bl = pa[np.argmin(pa[:, 0] + pa[:, 1] * 0.0001 + pa[:, 1])]
        lower = pa[pa[:, 1] < np.percentile(pa[:, 1], 25)]
        p_left, p_right = lower[np.argmin(lower[:, 0])], lower[np.argmax(lower[:, 0])]
        for pt, corner in ((p_left, (0, 1)), (p_right, (1, 1))):
            con = ConnectionPatch(xyA=pt, coordsA=axa.transData, xyB=corner, coordsB=axk.transAxes,
                                  color="0.35", lw=0.5, ls=(0, (2, 2)), zorder=0)
            fig.add_artist(con)

    # legend
    handles = [Line2D([], [], color=TRAIN_COLOR, lw=LW_TRAIN, label="Training region (PEI)"),
               Patch(fc="none", ec=WIN_COLOR, lw=LW_WIN, label="Test windows (NB A, NB B, ON A, ON B)"),
               Line2D([], [], color="white", lw=0.8, path_effects=[patheffects.withStroke(linewidth=1.8, foreground="0.25")],
                      label="Provincial / state boundary")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=FS_LEGEND,
               bbox_to_anchor=(0.5, fy(2.5)), handlelength=2.0, columnspacing=1.8, borderaxespad=0.0)   # v6: 2.5 mm under the legend

    stem = OUT / "Fig01_study_area"
    fig.savefig(f"{stem}.png", dpi=DPI)
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.tif", dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"saved {stem}.png/.pdf/.tif  ({FIG_W_MM} x {H_mm:.0f} mm, font: {family})")


if __name__ == "__main__":
    main()
