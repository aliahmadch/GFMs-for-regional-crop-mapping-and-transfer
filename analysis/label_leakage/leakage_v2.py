"""Fix 5 - AlphaEarth leakage check, v2 (, 5 Dec 2026): v1 + PEI held-out east field points + raw label kept.
v1 = leakage_prepare.py (unchanged).
Original docstring: (data step, needs rasterio + scikit-learn).
Question: does AlphaEarth look good only because its embedding already 'knows' the ACI map (the labels we train
and score windows with)? If so, a classifier on AlphaEarth should copy the ACI map where the ACI map is WRONG,
i.e. at AAFC field points whose ACI pixel disagrees with the field label, more often than the same classifier on
Sentinel-2 does.
Design (one controlled comparison, only the feature space differs):
  training  : the same PEI pixels for both spaces (training area west of the held-out east test area, ACI labels),
              balanced N_PER_CLASS per class, seeds 42-44; Random forest, 300 trees.
  features  : Sentinel-2 = 24 bands + NDVI + NDWI per date (36); AlphaEarth = 64 embedding bands.
  scoring   : AAFC field points in Ontario and New Brunswick inside tiles that have both feature spaces.
              ACI label = band 25 of the fm tile at the point pixel.
Outputs (out_dir): leak_points.csv (one row per point x space x seed), leak_summary.csv
Usage: python3 leakage_v2.py <fm_dir> <ae_dir> <gt_dir> <out_dir>
"""
import sys, json, pathlib, numpy as np, pandas as pd, rasterio
from rasterio.warp import transform
from sklearn.ensemble import RandomForestClassifier
FM, AE, GT, OUT = map(pathlib.Path, sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
CODE2IDX = {177: 0, 122: 1, 133: 2, 147: 3, 140: 4}
PEI_TEST_XMIN = 2414400.0          # from the v5 log: held-out east test area starts here (EPSG:3979)
BUF = 224 * 30                     # one patch width, as in v5 spatial_split3
N_PER_CLASS = 30000                # = AE_PIX_PER_CLASS in v5
SEEDS = [42, 43, 44]

def s2_feats(S):                   # S: (24, n) = 4 dates x (B2,B3,B4,B8A,B11,B12)
    S = S.astype(np.float32); out = [S]
    for t in range(4):
        b3, b4, b8a = S[t*6+1], S[t*6+2], S[t*6+3]
        out.append(((b8a - b4) / (b8a + b4 + 1e-6))[None]); out.append(((b3 - b8a) / (b3 + b8a + 1e-6))[None])
    return np.concatenate(out).T

def pairs():
    for ae in sorted(AE.glob("*_ae_emb_2020-*.tif")):
        fm = FM / ae.name.replace("_ae_emb_", "_fm_stack_")
        if fm.exists(): yield ae.name.split("_")[0], fm, ae

# ---- training pixels (PEI, west of the test area)
rng = np.random.default_rng(0); pool = {c: [] for c in range(5)}
for region, fm, ae in pairs():
    if region != "PEI": continue
    with rasterio.open(fm) as f, rasterio.open(ae) as e:
        assert f.transform == e.transform and f.shape == e.shape
        S = f.read().astype(np.float32); E = e.read(list(range(1, 65))).astype(np.float32); T = f.transform
    lab = S[24]; H, W = lab.shape
    xc = T.c + (np.arange(W) + 0.5) * T.a
    ok = (lab >= 0) & (lab <= 4) & np.all(np.isfinite(S[:24]), 0) & np.all(S[:24] != -9999, 0) \
         & np.all(np.isfinite(E), 0) & np.any(E != 0, 0) & (xc < PEI_TEST_XMIN - BUF)[None, :]
    for c in range(5):
        idx = np.flatnonzero((ok & (lab == c)).ravel())
        idx = rng.choice(idx, min(len(idx), N_PER_CLASS * 2), replace=False)
        pool[c].append((S[:24].reshape(24, -1)[:, idx], E.reshape(64, -1)[:, idx].T))
    print("train pixels read from", fm.name, flush=True)
tr = {}
for c in range(5):
    s = np.concatenate([p[0] for p in pool[c]], 1); e = np.concatenate([p[1] for p in pool[c]])
    tr[c] = (s, e); print(CLASSES[c], s.shape[1], "candidate px")

# ---- field points (ON, NB) at pixels covered by both spaces
def load_gt(name):
    d = pd.read_csv(GT / name)
    d = d[d.crop_class.isin(CODE2IDX)].copy(); d["field"] = d.crop_class.map(CODE2IDX); return d.reset_index(drop=True)
pts = []
for region, fname in (("ON", "ON_ground_truth_2020_points.csv"), ("NB", "NB_ground_truth_2020_points.csv")):
    g = load_gt(fname); seen = np.zeros(len(g), bool)
    for reg, fm, ae in pairs():
        if reg[:2] != region: continue
        with rasterio.open(fm) as f, rasterio.open(ae) as e:
            xs, ys = transform("EPSG:4326", f.crs, list(g.longitude), list(g.latitude))
            r, c = rasterio.transform.rowcol(f.transform, xs, ys); r, c = np.asarray(r), np.asarray(c)
            ins = (r >= 0) & (r < f.height) & (c >= 0) & (c < f.width) & ~seen
            if not ins.any(): continue
            S = f.read().astype(np.float32); E = e.read(list(range(1, 65))).astype(np.float32)
        rr, cc = r[ins], c[ins]
        s = S[:24, rr, cc]; ee = E[:, rr, cc].T; aci = S[24, rr, cc]
        valid = np.all(np.isfinite(s), 0) & np.all(s != -9999, 0) & np.all(np.isfinite(ee), 1) & np.any(ee != 0, 1)
        k = np.flatnonzero(ins)
        for j in range(len(k)):
            if not valid[j]: continue
            a = int(aci[j]) if np.isfinite(aci[j]) and 0 <= aci[j] <= 4 else -1
            pts.append(dict(region=region, tile=fm.name, pid=int(k[j]), field=int(g.field[k[j]]), landname=g.LANDNAME[k[j]],
                            aci=a, s2=s[:, j], ae=ee[j]))
        seen |= ins
# ---- v2: PEI held-out east field points (x >= PEI_TEST_XMIN, same rule as the paper's PEI point test)
import json as _json
g = pd.read_csv(GT / "PEI_ground_truth_2020_features_FULL (1).csv")
g = g[g.crop_class.isin(CODE2IDX)].copy(); g["field"] = g.crop_class.map(CODE2IDX)
ll = np.array([np.asarray(_json.loads(v)["coordinates"][0])[:-1].mean(0) for v in g[".geo"]])   # points are stored as ~50 m buffer polygons: use the ring centre
g["longitude"], g["latitude"] = ll[:, 0], ll[:, 1]
g = g.reset_index(drop=True); seen = np.zeros(len(g), bool)
for reg, fm, ae in pairs():
    if reg != "PEI": continue
    with rasterio.open(fm) as f, rasterio.open(ae) as e:
        xs, ys = transform("EPSG:4326", f.crs, list(g.longitude), list(g.latitude))
        xs = np.asarray(xs)
        r, c = rasterio.transform.rowcol(f.transform, xs, ys); r, c = np.asarray(r), np.asarray(c)
        ins = (r >= 0) & (r < f.height) & (c >= 0) & (c < f.width) & ~seen & (xs >= PEI_TEST_XMIN)
        if not ins.any(): continue
        S = f.read().astype(np.float32); E = e.read(list(range(1, 65))).astype(np.float32)
    rr, cc = r[ins], c[ins]
    s = S[:24, rr, cc]; ee = E[:, rr, cc].T; aci = S[24, rr, cc]
    valid = np.all(np.isfinite(s), 0) & np.all(s != -9999, 0) & np.all(np.isfinite(ee), 1) & np.any(ee != 0, 1)
    k = np.flatnonzero(ins)
    for j in range(len(k)):
        if not valid[j]: continue
        a = int(aci[j]) if np.isfinite(aci[j]) and 0 <= aci[j] <= 4 else -1
        pts.append(dict(region="PEI-east", tile=fm.name, pid=int(k[j]), field=int(g.field[k[j]]), landname=g.LANDNAME[k[j]],
                        aci=a, s2=s[:, j], ae=ee[j]))
    seen |= ins
P = pd.DataFrame(pts); print(P.groupby("region").size().to_dict(), "points with both feature spaces")
Xs_pts = s2_feats(np.stack(P.s2.values, 1)); Xe_pts = np.stack(P.ae.values)

rows = []
for seed in SEEDS:
    r2 = np.random.default_rng(seed); Ys, Xs_tr, Xe_tr = [], [], []
    for c in range(5):
        s, e = tr[c]; k = r2.choice(s.shape[1], min(s.shape[1], N_PER_CLASS), replace=False)
        Xs_tr.append(s2_feats(s[:, k])); Xe_tr.append(e[k]); Ys += [c] * len(k)
    Ys = np.array(Ys)
    for space, Xtr, Xte in (("Sentinel-2", np.concatenate(Xs_tr), Xs_pts), ("AlphaEarth", np.concatenate(Xe_tr), Xe_pts)):
        m = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed, min_samples_leaf=2).fit(Xtr, Ys)
        pr = m.predict(Xte)
        for i, p in enumerate(pr):
            rows.append([space, seed, P.region[i], P.pid[i], P.field[i], P.aci[i], int(p), P.landname[i]])
        print(seed, space, "done", flush=True)
L = pd.DataFrame(rows, columns=["space", "seed", "region", "pid", "field", "aci", "pred", "landname"])
L.to_csv(OUT / "leak_points.csv", index=False)

def summ(d):
    dis = d[(d.aci >= 0) & (d.aci != d.field)]; agr = d[d.aci == d.field]
    return pd.Series(dict(n=len(d), acc_field=(d.pred == d.field).mean(), acc_aci=(d.pred == d.aci).mean(),
                          n_agree=len(agr), acc_agree=(agr.pred == agr.field).mean(),
                          n_disagree=len(dis), follows_field=(dis.pred == dis.field).mean(),
                          follows_aci=(dis.pred == dis.aci).mean(), neither=((dis.pred != dis.aci) & (dis.pred != dis.field)).mean()))
S = L.groupby(["region", "space", "seed"]).apply(summ).reset_index()
S.to_csv(OUT / "leak_summary.csv", index=False); print(S.round(3).to_string())
print(S.groupby(["region", "space"]).mean(numeric_only=True).round(3).to_string())
