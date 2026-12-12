"""Prepares the data for Fig. 12 from results/shift_vs_drop and results/.
"""
import pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; B = HERE.parents[1]; OUT = HERE / "data"; OUT.mkdir(exist_ok=True)
C = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
AE = ["AlphaEarth + RF", "AlphaEarth + XGBoost", "AlphaEarth + U-Net head"]
SUPPORT_MIN = 20000                       # "crops with >= 20,000 target pixels" row of (d)

def spearmanr(x, y):
    rx, ry = pd.Series(np.asarray(x, float)).rank().values, pd.Series(np.asarray(y, float)).rank().values
    if rx.std() == 0 or ry.std() == 0: return (np.nan,)
    return (np.corrcoef(rx, ry)[0, 1],)

d = pd.read_csv(B / "results/results_summary.csv"); sh = pd.read_csv(B / "figures/Fig11_domain_shift/data/fig5_shift.csv")
assert set(d.Protocol) == {"v5"}, "results must be v5"
rows = []
for m, g in d[d["Condition short"].isin(["PEI test", "ON", "NB"])].groupby("Model short"):
    g = g.set_index("Condition short"); sp = "AlphaEarth" if m in AE else "Sentinel-2"
    for t in ("ON", "NB"):
        for c in C:
            s = sh[(sh.space == sp) & (sh.target == t) & (sh["class"] == c)].iloc[0]
            rows.append(dict(model=m, space=sp, target=t, cls=c,
                             recall_pei=g.loc["PEI test", f"Recall {c} mean"], recall_target=g.loc[t, f"Recall {c} mean"],
                             f1_pei=g.loc["PEI test", f"F1 {c} mean"], f1_target=g.loc[t, f"F1 {c} mean"],
                             support_target=g.loc[t, f"Support {c} mean"],
                             offset=s.rel_shift, nc_recall=s.nc_recall, nc_recall_pei=s.nc_recall_pei))
M = pd.DataFrame(rows)
M["recall_drop"] = M.recall_pei - M.recall_target; M["f1_drop"] = M.f1_pei - M.f1_target
M["structure_loss"] = M.nc_recall_pei - M.nc_recall
U = M.groupby(["space", "target", "cls"]).mean(numeric_only=True).reset_index()
U["n_models"] = M.groupby(["space", "target", "cls"]).size().values
rng_ = M.groupby(["space", "target", "cls"]).recall_drop.agg(["min", "max"]).reset_index()
U["recall_drop_min"], U["recall_drop_max"] = rng_["min"].values, rng_["max"].values
M.to_csv(OUT / "fig10_models.csv", index=False); U.to_csv(OUT / "fig10_units.csv", index=False)

rng = np.random.default_rng(0)            # one generator, used in the same order as shift_vs_drop.py
def stat(x, y, n_boot=10000, n_perm=10000):
    x, y = np.asarray(x), np.asarray(y); rho = spearmanr(x, y)[0]; n = len(x)
    bi = rng.integers(0, n, (n_boot, n)); bs = np.array([spearmanr(x[i], y[i])[0] for i in bi]); bs = bs[np.isfinite(bs)]
    perm = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(n_perm)])
    return rho, *np.percentile(bs, [2.5, 97.5]), (np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (n_perm + 1), n

R = []
def add(block, key, label, g, y="recall_drop"):
    for x in ("structure_loss", "offset"):
        r, lo, hi, p, n = stat(g[x], g[y]); R.append(dict(block=block, key=key, label=label, predictor=x, outcome=y,
                                                          rho=r, lo95=lo, hi95=hi, p_perm=p, n=n))
# 1) the original order of shift_vs_drop.py (keeps its numbers identical)
orig = {}
for scope, g in (("ON + NB", U), ("ON", U[U.target == "ON"]), ("NB", U[U.target == "NB"])):
    for y in ("recall_drop", "f1_drop"):
        for x in ("structure_loss", "offset"):
            orig[(scope, y, x)] = stat(g[x], g[y])
def put(key, label, scope, y):
    for x in ("structure_loss", "offset"):
        r, lo, hi, p, n = orig[(scope, y, x)]
        R.append(dict(block="pooled", key=key, label=label, predictor=x, outcome=y, rho=r, lo95=lo, hi95=hi, p_perm=p, n=n))
put("all_recall", "All units, recall", "ON + NB", "recall_drop")
put("all_f1", "All units, F1", "ON + NB", "f1_drop")
put("on", "Ontario", "ON", "recall_drop")
put("nb", "New Brunswick", "NB", "recall_drop")
# 2) extra rows (drawn after the original ones, so they never change them)
add("pooled", "big", "Crops ≥ 20,000 px", U[U.support_target >= SUPPORT_MIN])
add("pooled", "s2", "Sentinel-2 space", U[U.space == "Sentinel-2"])
add("pooled", "ae", "AlphaEarth space", U[U.space == "AlphaEarth"])
P = U.pivot_table(index=["target", "cls"], columns="space", values=["offset", "structure_loss", "recall_drop"])
DL = pd.DataFrame({k: P[(k, "AlphaEarth")] - P[(k, "Sentinel-2")] for k in ("offset", "structure_loss", "recall_drop")})
DL.reset_index().to_csv(OUT / "fig10_pairs_change.csv", index=False)
add("pooled", "change", "Change S2 → AlphaEarth", DL)
for m, g in M.groupby("model"):           # each model alone: rho only (n = 10), no CI drawn
    for x in ("structure_loss", "offset"):
        R.append(dict(block="model", key=m, label=m, predictor=x, outcome="recall_drop",
                      rho=spearmanr(g[x], g.recall_drop)[0], lo95=np.nan, hi95=np.nan, p_perm=np.nan, n=len(g)))
pd.DataFrame(R).to_csv(OUT / "fig10_rho.csv", index=False)

# Theil-Sen line (median of pairwise slopes; intercept = median of y - b x) and a 95% band from 2,000 bootstrap
# resamples of the 20 units (own generator, seed 1)
def theil_sen(x, y):
    i, j = np.triu_indices(len(x), 1); dx = x[j] - x[i]; ok = dx != 0
    b = np.median((y[j] - y[i])[ok] / dx[ok]); return b, np.median(y - b * x)
F = []; rb = np.random.default_rng(1)
for x in ("offset", "structure_loss"):                      # line and band drawn over the observed x range only
    xv, yv = U[x].values, U.recall_drop.values; b, a = theil_sen(xv, yv); grid = np.linspace(xv.min(), xv.max(), 101)
    boots = []
    for _ in range(2000):
        k = rb.integers(0, len(xv), len(xv))
        if np.ptp(xv[k]) == 0: continue
        bb, aa = theil_sen(xv[k], yv[k]); boots.append(aa + bb * grid)
    q = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    F += [dict(predictor=x, x=g_, fit=a + b * g_, lo95=l_, hi95=h_, slope=b, intercept=a) for g_, l_, h_ in zip(grid, *q)]
pd.DataFrame(F).to_csv(OUT / "fig10_fit.csv", index=False)

S = pd.DataFrame(R)
for _, r in S[S.block == "pooled"].iterrows():
    print(f"{r.label:28s} {r.predictor:15s} {r.outcome:12s} rho {r.rho:5.2f} ({r.lo95:5.2f} to {r.hi95:5.2f}) p {r.p_perm:.4f} n {r.n}")
for _, r in S[S.block == "model"].pivot(index="key", columns="predictor", values="rho").iterrows():
    print(f"{_:28s} structure {r.structure_loss:5.2f} offset {r.offset:5.2f}")
for x in ("offset", "structure_loss"):
    f = pd.DataFrame(F); f = f[f.predictor == x].iloc[0]; print(x, "Theil-Sen slope", round(f.slope, 3), "intercept", round(f.intercept, 3))
