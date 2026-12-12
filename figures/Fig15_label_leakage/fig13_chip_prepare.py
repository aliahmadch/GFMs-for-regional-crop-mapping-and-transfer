"""Fig 13 panel (a) data: small Sentinel-2 and ACI chips around disputed field points (, 7 Dec 2026).
Needs rasterio (cloud). Reads the same tiles and AAFC field points as the leakage check, and leak_points.csv to find
the disputed points (ACI shows a different study crop than the field record).
Writes data/fig13_chips.npz: for each candidate point, rgb (4 dates x H x W x 3, reflectance), aci (H x W, class
index or -1), centre offset, region, pid, field, aci label, seed-42 predictions.
Usage: python3 fig13_chip_prepare.py <fm_dir> <gt_dir> <leak_points.csv> <out_dir>
"""
import sys, pathlib, numpy as np, pandas as pd, rasterio
from rasterio.warp import transform
FM, GT, LP, OUT = map(pathlib.Path, sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
CODE2IDX = {177: 0, 122: 1, 133: 2, 147: 3, 140: 4}
HALF = 12                                    # 25 x 25 px chip
L = pd.read_csv(LP); L = L[L.seed == 42]
W = L.pivot_table(index=["region", "pid", "field", "aci"], columns="space", values="pred").reset_index()
D = W[(W.aci >= 0) & (W.aci != W.field) & (W.region.isin(["ON", "NB"]))]
out = {}
for region, fname in (("ON", "ON_ground_truth_2020_points.csv"), ("NB", "NB_ground_truth_2020_points.csv")):
    g = pd.read_csv(GT / fname); g = g[g.crop_class.isin(CODE2IDX)].reset_index(drop=True)
    d = D[D.region == region]
    for fm in sorted(FM.glob(f"{region}_*_fm_stack_2020-*.tif")):
        with rasterio.open(fm) as f:
            xs, ys = transform("EPSG:4326", f.crs, list(g.longitude[d.pid]), list(g.latitude[d.pid]))
            r, c = rasterio.transform.rowcol(f.transform, xs, ys)
            for (_, row), rr, cc in zip(d.iterrows(), r, c):
                key = f"{region}_{int(row.pid)}"
                if key in out or not (HALF <= rr < f.height - HALF and HALF <= cc < f.width - HALF): continue
                win = rasterio.windows.Window(cc - HALF, rr - HALF, 2 * HALF + 1, 2 * HALF + 1)
                S = f.read(window=win).astype(np.float32)
                rgb = np.stack([np.stack([S[t*6+2], S[t*6+1], S[t*6+0]], -1) for t in range(4)])
                aci = S[24]; aci = np.where(np.isfinite(aci) & (aci >= 0) & (aci <= 4), aci, -1).astype(np.int8)
                out[key] = dict(rgb=rgb, aci=aci, region=region, pid=int(row.pid), field=int(row.field), aci_lab=int(row.aci),
                                s2=int(row["Sentinel-2"]), ae=int(row["AlphaEarth"]), tile=fm.name, res=f.transform.a)
print(len(out), "chips:", list(out))
np.savez_compressed(OUT / "fig13_chips.npz", **{f"{k}__{n}": np.asarray(v) for k, dd in out.items() for n, v in dd.items()})
