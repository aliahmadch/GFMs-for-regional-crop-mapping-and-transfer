#!/usr/bin/env python3
"""Prepares the map crop for panel D of Fig. 3 from the prediction-map tiles (results/prediction_maps).
"""
import sys
from pathlib import Path
import numpy as np
import rasterio

MAPS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
TILE = "ON_A_0000000000-0000000000"
MODEL = "AlphaEarth_2020_XGBoost"
STACK = ["Sentinel-2_24_bands_NDVI_NDWI_RandomForest", "Prithvi-EO-2.0-300M_full_fine-tune"]   # drawn behind, as the "12 models" stack
CROP, STEP = 300, 50                       # 300 px x 30 m = 9 km

with rasterio.open(MAPS / f"ref__ACI_2020__{TILE}.tif") as r:
    ref = r.read(1)
with rasterio.open(MAPS / f"pred__{MODEL}__seed42__{TILE}.tif") as r:
    pred = r.read(1)
valid = (ref < 5) & (pred < 5)
best, bij = -1, None
for i in range(0, ref.shape[0] - CROP + 1, STEP):
    for j in range(0, ref.shape[1] - CROP + 1, STEP):
        v = valid[i:i + CROP, j:j + CROP]
        n_cls = len(np.unique(ref[i:i + CROP, j:j + CROP][v]))
        score = v.mean() + 0.05 * n_cls
        if score > best:
            best, bij = score, (i, j)
i, j = bij
sl = np.s_[i:i + CROP, j:j + CROP]
extra = []
for m in STACK:
    with rasterio.open(MAPS / f"pred__{m}__seed42__{TILE}.tif") as r:
        extra.append(r.read(1)[sl])
np.savez_compressed(OUT, ref=ref[sl], pred=pred[sl], stack=np.stack(extra), tile=TILE, model=MODEL,
                    stack_models=np.array(STACK), origin=np.array(bij))
v = valid[sl]
print("crop", bij, "valid", round(v.mean(), 3), "classes", np.unique(ref[sl][v]),
      "agreement", round((ref[sl][v] == pred[sl][v]).mean(), 3))
