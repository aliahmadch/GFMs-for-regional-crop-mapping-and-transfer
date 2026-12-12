"""Prepares the data for Fig. 15. Usage: python fig13_prepare.py <leak_points.csv> <control_points.csv> <out_dir>
"""
import sys, math, pathlib, numpy as np, pandas as pd
LP, CP, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
REG_ORDER = {"ON": 0, "NB": 1, "PEI-east": 2}
CAT_ORDER = {"agree": 0, "other": 1, "disputed": 2}
def cat(field, aci): return "agree" if aci == field else ("other" if aci < 0 else "disputed")
def outcome(pred, field, aci): return "aci" if pred == aci else ("field" if pred == field else "neither")
def wide(L, seed, extra=()):
    d = L[L.seed == seed]
    w = d.pivot_table(index=["region", "pid", "field", "aci", *extra], columns="space", values="pred").reset_index()
    w.columns.name = None; w = w.rename(columns={"Sentinel-2": "s2", "AlphaEarth": "ae"})
    w["s2"], w["ae"] = w.s2.astype(int), w.ae.astype(int)
    w["cat"] = [cat(f, a) for f, a in zip(w.field, w.aci)]
    w["s2_out"] = [outcome(p, f, a) for p, f, a in zip(w.s2, w.field, w.aci)]
    w["ae_out"] = [outcome(p, f, a) for p, f, a in zip(w.ae, w.field, w.aci)]
    return w
def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n; return min(1.0, p)

L = pd.read_csv(LP)
# ---- (b), (c): seed-42 point table in grid order (region, then group, then pid)
P = wide(L, 42)
P["ro"], P["co"] = P.region.map(REG_ORDER), P.cat.map(CAT_ORDER)
P = P.sort_values(["ro", "co", "pid"]).reset_index(drop=True); P["grid_index"] = np.arange(len(P))
P.drop(columns=["ro", "co"]).to_csv(OUT / "fig13_points.csv", index=False)

# ---- (e) + seed checks: accuracy against the field record per group and seed
rows, trows = [], []
for seed in sorted(L.seed.unique()):
    w = wide(L, seed)
    groups = {"all": w, "agree": w[w.cat == "agree"], "other": w[w.cat == "other"], "disputed": w[w.cat == "disputed"]}
    for g, d in groups.items():
        rows.append(dict(seed=seed, group=g, n=len(d), s2_correct=int((d.s2 == d.field).sum()), ae_correct=int((d.ae == d.field).sum()),
                         s2_acc=(d.s2 == d.field).mean(), ae_acc=(d.ae == d.field).mean()))
    d = groups["disputed"]; a, s = (d.ae_out == "aci").values, (d.s2_out == "aci").values
    b, c = int((a & ~s).sum()), int((s & ~a).sum())
    diff = a.astype(int) - s.astype(int)
    rng = np.random.default_rng(1); bs = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(1)
    k = 0
    while mcnemar_exact(b + k, c) >= 0.05: k += 1           # extra AlphaEarth-only copies needed for p < 0.05
    trows.append(dict(seed=seed, n=len(d), s2_aci=int(s.sum()), ae_aci=int(a.sum()), only_ae=b, only_s2=c,
                      diff=diff.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), mcnemar_p=mcnemar_exact(b, c),
                      flag_extra=k, flag_ae_aci=int(a.sum()) + k, flag_p=mcnemar_exact(b + k, c),
                      s2_field=int((d.s2_out == "field").sum()), ae_field=int((d.ae_out == "field").sum())))
G = pd.DataFrame(rows); G.to_csv(OUT / "fig13_groups.csv", index=False)
T = pd.DataFrame(trows); T.to_csv(OUT / "fig13_tests.csv", index=False)

# ---- (d) planted-leak control
C = pd.read_csv(CP)
C["cat"] = [cat(f, a) for f, a in zip(C.field, C.aci)]
D = C[C.cat == "disputed"]
K = D.assign(side_aci=(D.pred == D.aci)).groupby(["space", "strength", "seed"]).agg(n=("side_aci", "size"), aci=("side_aci", "sum")).reset_index()
K["share"] = K.aci / K.n
A = C[C.cat == "agree"].assign(ok=lambda d: d.pred == d.field).groupby(["space", "strength", "seed"]).ok.mean().rename("acc_agree").reset_index()
K = K.merge(A, on=["space", "strength", "seed"]); K.to_csv(OUT / "fig13_control.csv", index=False)
# strength 0 must equal the real check
for _, r in T.iterrows():
    for sp, col in (("Sentinel-2", "s2_aci"), ("AlphaEarth", "ae_aci")):
        v = K[(K.space == sp) & (K.strength == 0) & (K.seed == r.seed)].aci.iloc[0]
        assert v == r[col], ("control strength 0 differs from the real check", sp, r.seed, v, r[col])
# ruled-out strength: seed-mean AlphaEarth + leak share crosses (Sentinel-2 real share + upper CI of the difference)
t42 = T[T.seed == 42].iloc[0]; bound = t42.s2_aci / t42.n + t42.ci_hi
M = K[K.space == "AlphaEarth"].groupby("strength").share.mean().reset_index()
x, y = M.strength.values, M.share.values
j = int(np.argmax(y > bound)); x0 = x[j - 1] + (bound - y[j - 1]) / (y[j] - y[j - 1]) * (x[j] - x[j - 1]) if j > 0 else x[0]
pd.DataFrame([dict(bound=bound, strength_at_bound=x0, first_strength_above=x[j])]).to_csv(OUT / "fig13_ruled_out.csv", index=False)
print(T.round(3).to_string()); print(G[G.seed == 42].round(3).to_string())
print(K.groupby(["space", "strength"]).share.agg(["mean", "min", "max"]).round(3).to_string()); print("bound", round(bound, 3), "strength at bound", round(x0, 3))
