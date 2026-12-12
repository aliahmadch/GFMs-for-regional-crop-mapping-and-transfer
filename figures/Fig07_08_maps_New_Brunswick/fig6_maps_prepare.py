"""Prepares the arrays and pixel ledgers for Figs. 7 and 8 from the prediction-map tiles (needs rasterio).
"""
import sys, pathlib, glob, json
import numpy as np, pandas as pd, rasterio
from sklearn.metrics import f1_score
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAPS = ROOT / "results" / "prediction_maps" / "P03_fig6_maps_v6"
WIN = sys.argv[1] if len(sys.argv) > 1 else "NB_A"
FILES = {"AlphaEarth_2020_XGBoost": "AlphaEarth + XGBoost", "AlphaEarth_2020_UNet_head": "AlphaEarth + U-Net head",
 "AlphaEarth_2020_RandomForest": "AlphaEarth + RF", "Prithvi-EO-2.0-300M_full_fine-tune": "Prithvi (fine-tuned)",
 "Prithvi-EO-2.0-300M_frozen_encoder": "Prithvi (frozen)", "TerraMind-v1-base_frozen_1_mid-season_step": "TerraMind (frozen)",
 "U-Net_ResNet34_6_bands_x_4_steps": "U-Net", "SegFormer-B0_6_bands_x_4_steps": "SegFormer-B0",
 "Sentinel-2_24_bands_NDVI_NDWI_XGBoost": "S2 + XGBoost", "Sentinel-2_24_bands_NDVI_NDWI_RandomForest": "S2 + RF",
 "UNet_control_6_bands_x_4_steps": "U-Net control (4 steps)", "UNet_control_6_bands_x_1_mid-season_step": "U-Net control (1 step)"}
S2, AE = "S2 + XGBoost", "AlphaEarth + XGBoost"
ZOOM_MODELS = ["S2 + XGBoost", "U-Net", "Prithvi (fine-tuned)", "U-Net control (4 steps)", "AlphaEarth + XGBoost"]  # same five as Fig 5
CLASSES = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
PAS = 1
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

def mf1(yt, yp): return f1_score(yt, yp, labels=sorted(set(yt.tolist())), average="macro", zero_division=0)   # classes present
def phantom(p, r): return (r == PAS) & (p != PAS) & (p != 255)
def pshare(p, r): return phantom(p, r).sum() / max((r == PAS).sum(), 1)

def ledger():
    rows = []
    for w in ("NB_A", "NB_B"):
        ref, _ = mosaic("ref__ACI_2020", w); v = ref != 255; tc = np.bincount(ref[v], minlength=5)
        for k, m in FILES.items():
            p, _ = mosaic(f"pred__{k}__seed42", w); pc = np.bincount(p[v], minlength=5)
            for c in range(5):
                rows.append({"window": w, "model": m, "class": CLASSES[c], "ref_px": int(tc[c]), "pred_px": int(pc[c]),
                             "ratio": pc[c] / tc[c], "hits_px": int(((p == c) & (ref == c)).sum())})
    pd.DataFrame(rows).to_csv(HERE / "data" / "fig6_ledger.csv", index=False)

def main():
    ref, tr = mosaic("ref__ACI_2020", WIN)
    P = {v: mosaic(f"pred__{k}__seed42", WIN)[0] for k, v in FILES.items()}
    v = ref != 255; crop = v & (ref != PAS)
    rows = [{"window": WIN, "model": m, "macro_f1_present_map": mf1(ref[v], P[m][v]), "oa_map": float(np.mean(ref[v] == P[m][v])),
             "phantom_px": int(phantom(P[m], ref).sum()), "phantom_share_of_pasture": float(pshare(P[m], ref)),
             "aci_crop_px": int(crop.sum()), "phantom_over_aci_crop": float(phantom(P[m], ref).sum() / crop.sum())} for m in P]
    pd.DataFrame(rows).to_csv(HERE / "data" / f"fig6_maps_{WIN}_window_scores.csv", index=False)
    nph = sum(phantom(p, ref).astype(np.uint8) for p in P.values()).astype(np.uint8); nph[ref != PAS] = 255
    # zoom block by the fixed rule
    d_win = pshare(P[S2], ref) - pshare(P[AE], ref)
    best = None
    for r0 in range(0, ref.shape[0] - ZB + 1, ZS):
        for c0 in range(0, ref.shape[1] - ZB + 1, ZS):
            sl = (slice(r0, r0 + ZB), slice(c0, c0 + ZB)); b = ref[sl]; bv = b != 255
            if bv.mean() < 0.40: continue
            if np.mean(b[bv] == 3) < 0.03: continue
            d = pshare(P[S2][sl], b) - pshare(P[AE][sl], b)
            key = (abs(d - d_win), -bv.mean())
            if best is None or key < best[0]: best = (key, r0, c0, d)
    _, zr, zc, zd = best
    sl = (slice(zr, zr + ZB), slice(zc, zc + ZB))
    zs = [{"window": WIN, "row0": zr, "col0": zc, "size_px": ZB, "model": m, "phantom_share_zoom": float(pshare(P[m][sl], ref[sl])),
           "macro_f1_present_zoom": mf1(ref[sl][v[sl]], P[m][sl][v[sl]])} for m in ZOOM_MODELS]
    pd.DataFrame(zs).to_csv(HERE / "data" / f"fig6_maps_{WIN}_zoom_scores.csv", index=False)
    np.savez_compressed(HERE / "data" / f"fig6_maps_{WIN}.npz", ref=ref, s2=P[S2], ae=P[AE], nphantom=nph,
                        zoom=np.stack([P[m][sl] for m in ZOOM_MODELS]), zoom_ref=ref[sl], zoom_nphantom=nph[sl],
                        zoom_rc=np.array([zr, zc, ZB]), zoom_models=np.array(ZOOM_MODELS), transform=np.array(tr)[:6], res=30.0)
    print(json.dumps({"window": WIN, "shape": ref.shape, "scored_px": int(v.sum()), "pasture_px": int((ref == PAS).sum()),
                      "aci_crop_px": int(crop.sum()), "phantom_share_diff_window": round(float(d_win), 4),
                      "zoom_row_col": [zr, zc], "phantom_share_diff_zoom": round(float(zd), 4)}))

if __name__ == "__main__":
    if WIN == "ledger": ledger()
    else: main()
