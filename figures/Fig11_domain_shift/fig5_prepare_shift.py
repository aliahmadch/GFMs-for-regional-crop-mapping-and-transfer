"""Fig 5 data: how far PEI, ON and NB pixels of the same crop sit apart in S2 feature space and in
AlphaEarth embedding space, and whether the PEI class structure still holds in the target region.
Reads paired tiles (same name stem, same grid):
  fm stack  <fm_dir>/<R>_fm_stack_2020-<rc>.tif  (24 S2 bands + band 25 = class 0-4)
  embedding <ae_dir>/<R>_ae_emb_2020-<rc>.tif     (64 AlphaEarth bands)
Outputs (out_dir):
  fig5_samples.npz  sampled features, labels, regions (4,000 px per region x class, seed 0)
  fig5_shift.csv    per space, target region and class:
                    rel_shift   = |centroid(target,c) - centroid(PEI,c)| / mean distance between PEI class centroids
                    nc_recall   = share of target pixels of class c assigned to class c by the nearest PEI class centroid
                    nc_recall_pei = same, PEI pixels (reference)
                    (features standardised with PEI statistics; classes with < 200 target pixels skipped)
  fig5_umap.csv     2-D UMAP of each feature space (all regions together)
Note: a domain classifier (logistic regression, PEI vs ON) gave AUC 0.99-1.00 in BOTH spaces, so AUC is saturated
and not used; the centroid measures above separate offset from class structure.
Usage: python3 fig5_prepare_shift.py <fm_dir> <ae_dir> <out_dir>
"""
import sys, pathlib, numpy as np, pandas as pd, rasterio
FM, AE, OUT = map(pathlib.Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
PER = 4000
MIN_TARGET = 200
rng = np.random.default_rng(0)
pool = {}
for ae in sorted(AE.glob("*_ae_emb_2020-*.tif")):
    fm = FM / ae.name.replace("_ae_emb_", "_fm_stack_")
    if not fm.exists(): continue
    region = ae.name.split("_")[0]
    with rasterio.open(fm) as f, rasterio.open(ae) as e:
        assert f.transform == e.transform and f.shape == e.shape, ae.name
        S = f.read().astype(np.float32); E = e.read(list(range(1, 65))).astype(np.float32)
    lab = S[24]
    ok = (lab >= 0) & (lab <= 4) & np.all(np.isfinite(S[:24]), 0) & np.all(S[:24] != -9999, 0) & np.all(np.isfinite(E), 0) & np.any(E != 0, 0)
    for c in range(5):
        m = ok & (lab == c)
        if m.sum() == 0: continue
        idx = np.flatnonzero(m.ravel()); idx = rng.choice(idx, min(len(idx), PER * 3), replace=False)
        pool.setdefault((region, c), []).append((S[:24].reshape(24, -1)[:, idx].T, E.reshape(E.shape[0], -1)[:, idx].T))
    print('read', ae.name, flush=True)
Xs, Xe, Y, R = [], [], [], []
for (region, c), parts in sorted(pool.items()):
    s = np.concatenate([p[0] for p in parts]); e = np.concatenate([p[1] for p in parts])
    k = rng.choice(len(s), min(len(s), PER), replace=False)
    Xs.append(s[k]); Xe.append(e[k]); Y += [c] * len(k); R += [region] * len(k)
Xs, Xe, Y, R = np.concatenate(Xs), np.concatenate(Xe), np.array(Y), np.array(R)
np.savez_compressed(OUT / "fig5_samples.npz", s2=Xs, ae=Xe, y=Y, region=R)
print({r: {CLASSES[c]: int(((R == r) & (Y == c)).sum()) for c in range(5)} for r in np.unique(R)})

rows = []
for name, X in (("Sentinel-2", Xs), ("AlphaEarth", Xe)):
    P = R == "PEI"; mu, sd = X[P].mean(0), X[P].std(0) + 1e-6
    Z = (X - mu) / sd
    cen = np.stack([Z[P & (Y == c)].mean(0) for c in range(5)])
    d_pei = np.mean([np.linalg.norm(cen[i] - cen[j]) for i in range(5) for j in range(i + 1, 5)])
    def nc(mask):
        d = ((Z[mask][:, None, :] - cen[None]) ** 2).sum(-1); return d.argmin(1)
    for tgt in ("ON", "NB"):
        for c in range(5):
            mt = (R == tgt) & (Y == c); mp = P & (Y == c)
            if mt.sum() < MIN_TARGET: continue
            shift = np.linalg.norm(Z[mt].mean(0) - cen[c]) / d_pei
            rows.append([name, tgt, CLASSES[c], shift, (nc(mt) == c).mean(), (nc(mp) == c).mean(), int(mt.sum()), int(mp.sum()), d_pei])
sh = pd.DataFrame(rows, columns=["space", "target", "class", "rel_shift", "nc_recall", "nc_recall_pei", "n_target", "n_pei", "mean_pei_centroid_dist"])
sh.to_csv(OUT / "fig5_shift.csv", index=False); print(sh.round(3).to_string(), flush=True)

import umap
from sklearn.preprocessing import StandardScaler
U = []
for name, X in (("Sentinel-2", Xs), ("AlphaEarth", Xe)):
    Z = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    U.append(pd.DataFrame({"space": name, "u1": Z[:, 0], "u2": Z[:, 1], "class": np.array(CLASSES)[Y], "region": R}))
pd.concat(U).to_csv(OUT / "fig5_umap.csv", index=False); print("umap done")
