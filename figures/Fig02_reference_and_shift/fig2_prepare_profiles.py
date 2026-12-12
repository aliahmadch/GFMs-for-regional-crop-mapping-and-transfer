"""Fig 2 data: per-class NDVI and SWIR profiles over the four 2020 S2 composites, by region.
Reads the fm stacks (band order: 4 dates x [B2,B3,B4,B8A,B11,B12], band 25 = ACI class index 0-4).
Writes data/fig2_profiles.csv (region, class, date, index, q10,q25,q50,q75,q90, n_pixels).
Usage: python3 fig2_prepare_profiles.py <tile_dir> <out_dir>
"""
import sys, pathlib, numpy as np, pandas as pd, rasterio
TILES, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
DATES = ["1 May–11 Jun", "12 Jun–23 Jul", "24 Jul–3 Sep", "4 Sep–16 Oct"]
B4, B8A, B11 = 2, 3, 4                       # 0-based within a date's 6 bands
MAXPIX = 300_000                              # per region x class (random, seed 0)
rng = np.random.default_rng(0)
acc = {}
for t in sorted(TILES.glob("*_fm_stack_2020-*.tif")):
    region = t.name.split("_")[0]             # PEI, NB, ON
    with rasterio.open(t) as s:
        a = s.read().astype(np.float32)
    lab = a[24]
    ok = np.isfinite(lab) & (lab >= 0) & (lab <= 4) & np.all(a[:24] != -9999, axis=0) & np.all(np.isfinite(a[:24]), axis=0)
    if not ok.any(): continue
    px = a[:24, ok].T.reshape(-1, 4, 6); lb = lab[ok].astype(int)
    for c in range(5):
        m = lb == c
        if m.any(): acc.setdefault((region, c), []).append(px[m])
rows = []
for (region, c), parts in acc.items():
    X = np.concatenate(parts); n = len(X)
    if n > MAXPIX: X = X[rng.choice(n, MAXPIX, replace=False)]
    ndvi = (X[:, :, B8A] - X[:, :, B4]) / (X[:, :, B8A] + X[:, :, B4] + 1e-6)
    ndmi = (X[:, :, B8A] - X[:, :, B11]) / (X[:, :, B8A] + X[:, :, B11] + 1e-6)
    for name, V in (("NDVI", ndvi), ("NDMI", ndmi)):
        q = np.nanpercentile(V, [10, 25, 50, 75, 90], axis=0)
        for d in range(4):
            rows.append([region, CLASSES[c], d, DATES[d], name, *q[:, d], n])
df = pd.DataFrame(rows, columns=["region", "class", "date_idx", "date", "index", "q10", "q25", "q50", "q75", "q90", "n_pixels"])
df.to_csv(OUT / "fig2_profiles.csv", index=False)
print(df[(df["index"] == "NDVI")].pivot_table(index=["class", "region"], columns="date_idx", values="q50").round(2))
print(df.groupby(["region", "class"]).n_pixels.first())
