"""Prepares the arrays and pixel ledgers for Figs. 5 and 6 from the prediction-map tiles (needs rasterio).
"""
import sys, pathlib, glob, json
import numpy as np, pandas as pd, rasterio
from sklearn.metrics import f1_score
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAPS = ROOT / "results" / "prediction_maps" / "P03_fig6_maps_v6"
WIN = sys.argv[1] if len(sys.argv) > 1 else "ON_A"
FILES = {"AlphaEarth_2020_XGBoost": "AlphaEarth + XGBoost", "AlphaEarth_2020_UNet_head": "AlphaEarth + U-Net head",
 "AlphaEarth_2020_RandomForest": "AlphaEarth + RF", "Prithvi-EO-2.0-300M_full_fine-tune": "Prithvi (fine-tuned)",
 "Prithvi-EO-2.0-300M_frozen_encoder": "Prithvi (frozen)", "TerraMind-v1-base_frozen_1_mid-season_step": "TerraMind (frozen)",
 "U-Net_ResNet34_6_bands_x_4_steps": "U-Net", "SegFormer-B0_6_bands_x_4_steps": "SegFormer-B0",
 "Sentinel-2_24_bands_NDVI_NDWI_XGBoost": "S2 + XGBoost", "Sentinel-2_24_bands_NDVI_NDWI_RandomForest": "S2 + RF",
 "UNet_control_6_bands_x_4_steps": "U-Net control (4 steps)", "UNet_control_6_bands_x_1_mid-season_step": "U-Net control (1 step)"}
S2, AE = "S2 + XGBoost", "AlphaEarth + XGBoost"
ZOOM_MODELS = ["S2 + XGBoost", "U-Net", "Prithvi (fine-tuned)", "U-Net control (4 steps)", "AlphaEarth + XGBoost"]  # best of each group in ON
CLASSES = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
ZB, ZS = 200, 50

def mosaic(prefix, win):
    parts, tr = {}, None
    for f in sorted(glob.glob(str(MAPS / f"{prefix}__{win}_*.tif"))):
        r0, c0 = [int(x) for x in f.rsplit(f"{win}_", 1)[1][:-4].split("-")]
        with rasterio.open(f) as r:
            parts[(r0, c0)] = r.read(1)
            if (r0, c0) == (0, 0): tr = r.transform
    H = max(r0 + a.shape[0] for (r0, c0), a in parts.items()); W = max(c0 + a.shape[1] for (r0, c0), a in parts.items())
    out = np.full((H, W), 255, np.uint8)
    for (r0, c0), a in parts.items(): out[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a
    return out, tr

def mf1(yt, yp): return f1_score(yt, yp, labels=range(5), average="macro", zero_division=0)

def main():
    ref, tr = mosaic("ref__ACI_2020", WIN)
    P = {v: mosaic(f"pred__{k}__seed42", WIN)[0] for k, v in FILES.items()}
    v = ref != 255
    # window scores (all scored pixels of this window; v5 tables use the 133 ON test patches of both windows)
    rows = [{"window": WIN, "model": m, "macro_f1_map": mf1(ref[v], P[m][v]), "oa_map": float(np.mean(ref[v] == P[m][v])),
             **{f"recall_{c}": float(np.mean(P[m][v & (ref == k)] == k)) for k, c in enumerate(CLASSES)}} for m in P]
    pd.DataFrame(rows).to_csv(HERE / "data" / f"fig5_maps_{WIN}_window_scores.csv", index=False)
    # states: 0 both correct, 1 only AlphaEarth, 2 only Sentinel-2, 3 both wrong, 255 not scored
    sc, ac = P[S2] == ref, P[AE] == ref
    st = np.select([sc & ac, ac & ~sc, sc & ~ac], [0, 1, 2], 3).astype(np.uint8); st[~v] = 255
    ncor = sum((P[m] == ref).astype(np.uint8) for m in P).astype(np.uint8); ncor[~v] = 255
    led = [{"window": WIN, "class": c, "n_pixels": int((v & (ref == k)).sum()),
            **{s: float(np.mean(st[v & (ref == k)] == i)) for i, s in enumerate(["both_correct", "only_alphaearth", "only_sentinel2", "both_wrong"])}}
           for k, c in enumerate(CLASSES)]
    led.append({"window": WIN, "class": "All", "n_pixels": int(v.sum()),
                **{s: float(np.mean(st[v] == i)) for i, s in enumerate(["both_correct", "only_alphaearth", "only_sentinel2", "both_wrong"])}})
    pd.DataFrame(led).to_csv(HERE / "data" / f"fig5_maps_{WIN}_ledger.csv", index=False)
    # zoom block by the fixed rule
    gain_win = mf1(ref[v], P[AE][v]) - mf1(ref[v], P[S2][v])
    best = None
    for r0 in range(0, ref.shape[0] - ZB + 1, ZS):
        for c0 in range(0, ref.shape[1] - ZB + 1, ZS):
            b = ref[r0:r0 + ZB, c0:c0 + ZB]; bv = b != 255
            if bv.mean() < 0.60: continue
            share = np.bincount(b[bv], minlength=5) / bv.sum()
            if (share >= 0.03).sum() < 4: continue
            g = mf1(b[bv], P[AE][r0:r0 + ZB, c0:c0 + ZB][bv]) - mf1(b[bv], P[S2][r0:r0 + ZB, c0:c0 + ZB][bv])
            key = (abs(g - gain_win), -bv.mean())
            if best is None or key < best[0]: best = (key, r0, c0, g)
    _, zr, zc, zg = best
    zs = [{"window": WIN, "row0": zr, "col0": zc, "size_px": ZB, "model": m,
           "macro_f1_zoom": mf1(ref[zr:zr + ZB, zc:zc + ZB][v[zr:zr + ZB, zc:zc + ZB]], P[m][zr:zr + ZB, zc:zc + ZB][v[zr:zr + ZB, zc:zc + ZB]])}
          for m in ZOOM_MODELS]
    pd.DataFrame(zs).to_csv(HERE / "data" / f"fig5_maps_{WIN}_zoom_scores.csv", index=False)
    np.savez_compressed(HERE / "data" / f"fig5_maps_{WIN}.npz", ref=ref, s2=P[S2], ae=P[AE], state=st, ncorrect=ncor,
                        zoom=np.stack([P[m][zr:zr + ZB, zc:zc + ZB] for m in ZOOM_MODELS]), zoom_ref=ref[zr:zr + ZB, zc:zc + ZB],
                        zoom_rc=np.array([zr, zc, ZB]), zoom_models=np.array(ZOOM_MODELS), transform=np.array(tr)[:6], res=30.0)
    print(json.dumps({"window": WIN, "shape": ref.shape, "scored_px": int(v.sum()), "gain_window": round(gain_win, 4),
                      "zoom_row_col": [zr, zc], "gain_zoom": round(zg, 4)}))

if __name__ == "__main__":
    main()
