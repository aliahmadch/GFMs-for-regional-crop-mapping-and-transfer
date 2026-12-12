#!/usr/bin/env python3
"""Fig. 3 (methodological framework): build the real-data assets.

Reads the project's own GeoTIFF exports, boundary files and field-point CSVs,
and writes one small file, data/fig3_assets.npz, plus data/fig3_assets.json
(provenance and recomputed counts). make_fig3_framework.py draws the figure
from these two files only, so the layout can be edited without the 600 MB of
source rasters.

Needs: numpy, rasterio, pyproj.
Run:   python fig3_prepare_assets.py            (paths from CONFIG below)
       FIG3_FM_DIR=... FIG3_AE_DIR=... python fig3_prepare_assets.py
Nothing in the source folders is modified.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from pyproj import Transformer

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent                 # figures/Fig03_framework
PROJECT = Path(os.environ.get("FIG3_PROJECT", HERE.parents[1]))
CFG = {
    # Sources (all read-only)
    "fm_dir": Path(os.environ.get("FIG3_FM_DIR", PROJECT / "crop_fm_testAOI_v2")),
    "ae_dir": Path(os.environ.get("FIG3_AE_DIR", PROJECT / "crop_ae_testAOI_v2")),
    "fig1_data": Path(os.environ.get("FIG3_FIG1_DATA", PROJECT / "figures/Fig01_study_area/data")),
    "gt_dir": Path(os.environ.get("FIG3_GT_DIR", PROJECT / "Archive/Data/Ground Truth Data")),
    "out_dir": Path(os.environ.get("FIG3_OUT", HERE / "data")),
    # Sample patch shown in panel A (same pixels in every input tile)
    "sample_tile": "PEI_fm_stack_2020-0000000000-0000002048.tif",
    "sample_ae": "PEI_ae_emb_2020-0000000000-0000002048.tif",
    "sample_row": 1792,
    "sample_col": 0,
    # Patch protocol (notebook logic, Archive/Notebooks/*_v4.ipynb)
    "patch": 224, "stride": 112, "scale_m": 30,
    "min_label_frac": 0.05, "min_feature_frac": 0.5,
    "test_frac": 0.30, "val_frac": 0.12,
    "expected": {"PEI": 437, "training": 217, "validation": 33, "test": 111},
    # S2 band order in the fm stacks: 4 dates x (B2,B3,B4,B8A,B11,B12), band 25 = label
    "rgb_bands_by_date": [(3, 2, 1), (9, 8, 7), (15, 14, 13), (21, 20, 19)],
    "map_date": 2,              # 24 Jul composite as the PEI backdrop
    "map_factor": 4,            # 30 m -> 120 m for the PEI map
    "thumb_px": 420,            # window thumbnails (lon/lat grid)
    "windows": {
        "NB_A": (-65.55, 45.75, -64.85, 46.25), "NB_B": (-64.85, 45.75, -64.15, 46.25),
        "ON_A": (-80.40, 43.90, -79.70, 44.40), "ON_B": (-81.45, 44.15, -80.75, 44.65),
    },
    "field_files": {
        "PEI": "PEI_ground_truth_2020_features_FULL (1).csv",
        "NB": "NB_ground_truth_2020_points.csv",
        "ON": "ON_ground_truth_2020_points.csv",
    },
    # ACI code -> class index used in the stacks (GEE remap)
    "code2idx": {177: 0, 122: 1, 133: 2, 147: 3, 140: 4, 145: 4, 146: 4},
}
NODATA = -9999
TO3979 = Transformer.from_crs(4326, 3979, always_xy=True)


def sa(a):
    return np.pad(a.cumsum(0, dtype=np.int64).cumsum(1, dtype=np.int64), ((1, 0), (1, 0)))


def bsum(a, r, c, p):
    return a[r + p, c + p] - a[r, c + p] - a[r + p, c] + a[r, c]


def patches_for_tile(path):
    """Candidate patches, exactly as the v4 notebooks / audit script filter them."""
    p, st = CFG["patch"], CFG["stride"]
    with rasterio.open(path) as src:
        assert src.crs.to_epsg() == 3979 and src.res == (30.0, 30.0), path
        x0, y0 = src.transform.c, src.transform.f
        lab = src.read(25)
        valid_lab = np.isfinite(lab) & (lab != NODATA) & (lab != 255)
        nvalid = np.zeros(lab.shape, np.int16)
        for b in range(1, 25):
            f = src.read(b)
            nvalid += (np.isfinite(f) & (f != NODATA))
    L, F = sa(valid_lab.astype(np.int32)), sa(nvalid.astype(np.int32))
    out = []
    for r in range(0, lab.shape[0] - p + 1, st):
        for c in range(0, lab.shape[1] - p + 1, st):
            if bsum(L, r, c, p) / p**2 < CFG["min_label_frac"]:
                continue
            if bsum(F, r, c, p) / (24 * p**2) < CFG["min_feature_frac"]:
                continue
            west, north = x0 + c * 30, y0 - r * 30
            out.append((path.name, r, c, west, north, west + p * 30 / 2))
    return out


def split(patches):
    """West-to-east split with buffers (v4 notebook logic)."""
    o = sorted(patches, key=lambda t: t[5])
    buf = CFG["patch"] * CFG["scale_m"]
    test_cut = o[int(len(o) * (1 - CFG["test_frac"]))][5]
    pool = [t for t in o if t[5] < test_cut - buf]
    val_cut = pool[int(len(pool) * (1 - CFG["val_frac"]))][5]
    g = {"training": [t for t in pool if t[5] < val_cut - buf],
         "validation": [t for t in pool if t[5] >= val_cut],
         "test": [t for t in o if t[5] >= test_cut + buf]}
    used = {t for v in g.values() for t in v}
    g["buffer"] = [t for t in o if t not in used]
    return g, (val_cut, test_cut)


def stretch(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def main():
    out = CFG["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    fm_tiles = sorted(CFG["fm_dir"].glob("PEI_fm_stack_2020-*.tif"))
    assert len(fm_tiles) == 6, f"expected 6 PEI optical tiles, found {len(fm_tiles)}"
    A, meta = {}, {"sources": {}, "counts": {}}

    # ---- A. sample patch: four S2 dates, AlphaEarth PCs, ACI labels ------------
    r0, c0, p = CFG["sample_row"], CFG["sample_col"], CFG["patch"]
    win = Window(c0, r0, p, p)
    with rasterio.open(CFG["fm_dir"] / CFG["sample_tile"]) as s:
        stack = s.read(window=win).astype("float64")
        bounds = rasterio.windows.bounds(win, s.transform)
    rgb = np.stack([np.stack([stack[b - 1] for b in bands], -1) for bands in CFG["rgb_bands_by_date"]])
    ok = np.isfinite(rgb).all(-1) & (rgb > 0).all(-1)
    lo, hi = np.percentile(rgb[ok], [2, 98])          # one shared stretch for all 4 dates
    A["s2_rgb"] = (stretch(rgb, lo, hi) ** 0.85 * 255).astype(np.uint8)
    lab = stack[24]
    lab = np.where(np.isfinite(lab) & (lab != NODATA), lab, 255).astype(np.uint8)
    A["aci"] = lab
    with rasterio.open(CFG["ae_dir"] / CFG["sample_ae"]) as s:
        assert tuple(rasterio.windows.bounds(win, s.transform)) == tuple(bounds)
        emb = s.read(list(range(1, 65)), window=win).astype("float64")
    X = emb.reshape(64, -1).T
    X = X - X.mean(0)
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    pcs = (X @ vt[:3].T).reshape(p, p, 3)
    for k in range(3):
        a, b = np.percentile(pcs[..., k], [2, 98])
        pcs[..., k] = stretch(pcs[..., k], a, b)
    A["ae_pc"] = (pcs * 255).astype(np.uint8)
    meta["sample"] = {"optical": f"crop_fm_testAOI_v2/{CFG['sample_tile']}",
                      "embedding": f"crop_ae_testAOI_v2/{CFG['sample_ae']}",
                      "row": r0, "col": c0, "bounds_epsg3979": list(bounds),
                      "s2_shared_stretch_2_98": [float(lo), float(hi)],
                      "ae_pc_variance_share": [float(v) for v in (sv[:3] ** 2 / (sv ** 2).sum())],
                      "aci_pixels_by_class": {int(k): int(v) for k, v in zip(*np.unique(lab, return_counts=True))}}

    # ---- B. PEI patch grid and split --------------------------------------
    pool = [t for f in fm_tiles for t in patches_for_tile(f)]
    groups, cuts = split(pool)
    cnt = {"PEI": len(pool), **{k: len(v) for k, v in groups.items()}}
    meta["counts"]["pei_patches"] = cnt
    meta["counts"]["cut_eastings_val_test"] = [float(c) for c in cuts]
    for k, v in CFG["expected"].items():
        assert cnt[k] == v, f"{k}: recomputed {cnt[k]} but Section 1 says {v}. Stop and check."
    for k in ("training", "validation", "test", "buffer"):
        A[f"fp_{k}"] = np.array([[t[3], t[4] - p * 30, t[3] + p * 30, t[4]] for t in groups[k]])
    sample_group = [k for k, v in groups.items() if any(t[0] == CFG["sample_tile"] and t[1] == r0 and t[2] == c0 for t in v)]
    meta["sample"]["split_group"] = sample_group

    # PEI backdrop mosaic (24 Jul RGB): full 30 m mosaic, then f x f block mean
    f = CFG["map_factor"]
    srcs = [rasterio.open(t) for t in fm_tiles]
    W = min(s.bounds.left for s in srcs); E = max(s.bounds.right for s in srcs)
    Sb = min(s.bounds.bottom for s in srcs); N = max(s.bounds.top for s in srcs)
    H30, W30 = int(round((N - Sb) / 30)), int(round((E - W) / 30))
    H30, W30 = H30 + (-H30) % f, W30 + (-W30) % f
    E, Sb = W + W30 * 30, N - H30 * 30
    full = np.full((3, H30, W30), np.nan, np.float32)
    bands = CFG["rgb_bands_by_date"][CFG["map_date"]]
    for s in srcs:
        d = s.read(list(bands)).astype(np.float32)
        d[(d == NODATA) | ~np.isfinite(d)] = np.nan
        r = int(round((N - s.bounds.top) / 30)); c = int(round((s.bounds.left - W) / 30))
        blk = full[:, r:r + s.height, c:c + s.width]
        full[:, r:r + s.height, c:c + s.width] = np.where(np.isnan(blk), d, blk)
        s.close()
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        mos = np.nanmean(full.reshape(3, H30 // f, f, W30 // f, f), axis=(2, 4))
    mos = np.moveaxis(mos, 0, -1).astype("float64")
    del full
    land = np.isfinite(mos).all(-1)
    mlo, mhi = np.nanpercentile(mos[land], [2, 98])
    A["pei_rgb"] = np.where(land[..., None], (stretch(mos, mlo, mhi) ** 0.85 * 255), 255).astype(np.uint8)
    A["pei_land"] = land
    A["pei_extent"] = np.array([W, E, Sb, N])

    # ---- C. window thumbnails (Fig. 1 S2 exports), lon/lat grid --------------
    tp = CFG["thumb_px"]
    for name, (w, s_, e, n) in CFG["windows"].items():
        src = CFG["fig1_data"] / ("fig1_b_s2_2020.tif" if name.startswith("NB") else "fig1_c_s2_2020.tif")
        lon = np.linspace(w, e, tp); lat = np.linspace(n, s_, int(round(tp * (n - s_) / (e - w))))
        LO, LA = np.meshgrid(lon, lat)
        X3, Y3 = TO3979.transform(LO, LA)
        with rasterio.open(src) as r:
            img = r.read()
            rr, cc = rasterio.transform.rowcol(r.transform, X3.ravel(), Y3.ravel())
            rr = np.asarray(rr).reshape(X3.shape); cc = np.asarray(cc).reshape(X3.shape)
            assert rr.min() >= 0 and cc.min() >= 0 and rr.max() < r.height and cc.max() < r.width, name
            A[f"win_{name}"] = np.moveaxis(img[:, rr, cc], 0, -1)
        meta["sources"][f"window_{name}"] = f"figures/Fig01_study_area/data/{src.name}"

    # Locator: province outlines + MODIS backdrop (Fig. 1 exports), EPSG:3979
    with open(CFG["fig1_data"] / "fig1_adm.geojson") as fh:
        adm = json.load(fh)
    rings, names = [], []
    for ft in adm["features"]:
        def flat(g):
            if g["type"] == "GeometryCollection":
                return [p for gg in g["geometries"] for p in flat(gg)]
            if g["type"] == "MultiPolygon":
                return g["coordinates"]
            return [g["coordinates"]] if g["type"] == "Polygon" else []
        for poly in flat(ft["geometry"]):
            ring = np.array(poly[0])
            x, y = TO3979.transform(ring[:, 0], ring[:, 1])
            rings.append(np.c_[x, y]); names.append(ft["properties"]["ADM1_NAME"])
    A["adm_xy"] = np.concatenate(rings)
    A["adm_len"] = np.array([len(r) for r in rings])
    A["adm_name"] = np.array(names)
    with rasterio.open(CFG["fig1_data"] / "fig1_a_modis_2020.tif") as r:
        loc_ext = (900000, 2700000, -700000, 560000)          # W, E, S, N in EPSG:3979
        wnd = rasterio.windows.from_bounds(loc_ext[0], loc_ext[2], loc_ext[1], loc_ext[3], r.transform)
        A["loc_rgb"] = np.moveaxis(r.read(window=wnd), 0, -1)
        A["loc_extent"] = np.array(rasterio.windows.bounds(wnd, r.transform))[[0, 2, 1, 3]]
    for name, (w, s_, e, n) in CFG["windows"].items():
        lon = np.r_[np.linspace(w, e, 20), np.full(20, e), np.linspace(e, w, 20), np.full(20, w)]
        lat = np.r_[np.full(20, s_), np.linspace(s_, n, 20), np.full(20, n), np.linspace(n, s_, 20)]
        A[f"winpoly_{name}"] = np.c_[TO3979.transform(lon, lat)]

    # ---- Field points (AAFC 2020) -------------------------------------------
    for reg, fn in CFG["field_files"].items():
        xs, ys, cl = [], [], []
        with open(CFG["gt_dir"] / fn, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if reg == "PEI":
                    ring = np.array(json.loads(row[".geo"])["coordinates"][0])
                    lon, lat = ring[:-1].mean(0)
                else:
                    lon, lat = float(row["longitude"]), float(row["latitude"])
                xs.append(lon); ys.append(lat); cl.append(CFG["code2idx"][int(row["crop_class"])])
        A[f"pts_{reg}"] = np.c_[xs, ys, cl]
        meta["counts"][f"field_{reg}"] = {"rows": len(cl), "by_class_idx": {int(k): int(v) for k, v in zip(*np.unique(cl, return_counts=True))}}
    meta["sources"].update({"s2_tiles": "crop_fm_testAOI_v2/" + ", ".join(t.name for t in fm_tiles),
                            "pei_backdrop": "crop_fm_testAOI_v2 PEI tiles, 24 Jul composite (B4,B3,B2), 120 m mean",
                            "locator": "figures/Fig01_study_area/data/fig1_a_modis_2020.tif + fig1_adm.geojson",
                            "field_points": {k: f"Archive/Data/Ground Truth Data/{v}" for k, v in CFG["field_files"].items()}})
    np.savez_compressed(out / "fig3_assets.npz", **A)
    (out / "fig3_assets.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["counts"], indent=1))
    print("sample split group:", sample_group)


if __name__ == "__main__":
    main()
