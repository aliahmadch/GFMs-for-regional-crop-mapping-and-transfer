"""Builds the v5 notebooks (main and label-scarcity runs) from the v4 foundation-model notebook.
"""
import json, sys, copy
from pathlib import Path
src, outdir = Path(sys.argv[1]), Path(sys.argv[2])
nb = json.loads(src.read_text())
cells = nb['cells']
def S(i): return ''.join(cells[i]['source'])
def put(i, s): cells[i]['source'] = s.splitlines(keepends=True)
def rep(i, a, b):
    s = S(i); assert s.count(a) == 1, (i, a[:60], s.count(a)); put(i, s.replace(a, b))

# ---- cell 2: configuration --------------------------------------------------------------
rep(2, "RUN_SEGFORMER      = False", "RUN_SEGFORMER      = True ")
rep(2, "RUN_S2_CLASSICAL   = False", "RUN_S2_CLASSICAL   = True ")
rep(2, "USE_SAVED_WEIGHTS = False", "USE_SAVED_WEIGHTS = True ")
rep(2, "SEEDS = [42, 43, 44]", """MODE = '__MODE__'                   # v5: 'main' = all 12 models x 3 seeds (fixes 1, 2, 4); 'scarcity' = label-scarcity runs x 3 seeds (fix 3)
RUN_UNET_TIER2 = True                # v5: Tier-2 U-Net (identical code to the conventional notebook) so all 12 models run in one session
SCARCITY_SEEDS = [42, 43, 44]
N_BOOT = 1000                        # v5: bootstrap resamples (patches for windows, points for field points)
SEEDS = [42, 43, 44]""")
put(2, S(2) + """
if MODE == 'scarcity':               # v5: label-scarcity = foundation-model experiment only (Tier 3 + its two U-Net controls)
    RUN_SCARCITY, RUN_SEGFORMER, RUN_S2_CLASSICAL, RUN_UNET_TIER2, RUN_GROUND_TRUTH = True, False, False, False, True
print('v5 MODE =', MODE)
""")

# ---- cell 15: metrics; add per-patch confusion, ownership and patch bootstrap ----------
rep(15, "         'Eval set': 'field points' if 'ground truth' in cond else 'ACI windows'}",
        "         'Eval set': 'field points' if 'ground truth' in cond else 'ACI windows',\n"
        "         'CI type': m.get('ci_type', 'point bootstrap' if np.isfinite(m['ci'][0]) else '')}")
put(15, S(15) + '''

# ===================== v5 additions (fixes 1 and 4) =====================
# Fix 4: PEI test patches overlap (stride 112). Each test pixel is now scored ONCE: it belongs to the
#        patch whose centre is nearest (standard sliding-window rule). NB and ON patches do not overlap,
#        so nothing changes there.
# Fix 1: per-patch confusion matrices are kept, and a 95% interval of Macro F1 is computed by resampling
#        whole patches (spatial bootstrap), so the interval reflects spatial correlation, not just seeds.
_YY, _XX = np.mgrid[0:PATCH, 0:PATCH]
_D0 = (_YY - (PATCH - 1) / 2) ** 2 + (_XX - (PATCH - 1) / 2) ** 2

def ownership(patches):
    """list of (PATCH,PATCH) bool masks: the pixels each patch is responsible for (no pixel counted twice)."""
    masks, by_tile = [None] * len(patches), {}
    for k, p in enumerate(patches): by_tile.setdefault(p['tile'], []).append(k)
    for t, ks in by_tile.items():
        H = max(patches[k]['i'] for k in ks) + PATCH; W = max(patches[k]['j'] for k in ks) + PATCH
        best = np.full((H, W), np.inf); own = np.full((H, W), -1)
        for k in ks:
            i, j = patches[k]['i'], patches[k]['j']
            b = best[i:i+PATCH, j:j+PATCH]; o = own[i:i+PATCH, j:j+PATCH]
            m = _D0 < b; b[m] = _D0[m]; o[m] = k
        for k in ks:
            i, j = patches[k]['i'], patches[k]['j']; masks[k] = own[i:i+PATCH, j:j+PATCH] == k
    return masks

def cm_of(yt, yp):
    return np.bincount(yt.astype(np.int64) * N_CLASSES + yp.astype(np.int64), minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)

def cm_to_labels(tot):
    yt = np.repeat(np.repeat(np.arange(N_CLASSES), N_CLASSES), tot.ravel())
    yp = np.repeat(np.tile(np.arange(N_CLASSES), N_CLASSES), tot.ravel())
    return yt, yp

def patch_boot(cms, classes, n_boot=None, seed=0):
    """95% interval of Macro F1 (present classes, fixed from the full sample) and of OA, resampling patches."""
    n_boot = n_boot or N_BOOT
    pres = np.array([CLASS_NAMES[c] in classes for c in range(N_CLASSES)])
    rng = np.random.default_rng(seed); f, a = [], []
    for _ in range(n_boot):
        tot = cms[rng.integers(0, len(cms), len(cms))].sum(0)
        tp = np.diag(tot).astype(float); den = 2 * tp + (tot.sum(0) - tp) + (tot.sum(1) - tp)
        f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
        f.append(f1[pres].mean()); a.append(tp.sum() / max(tot.sum(), 1))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(f), q(a)

CM_STORE = {}
def score_cms(name, cond, seed, cms):
    yt, yp = cm_to_labels(cms.sum(0))
    m = summarise(yt, yp)
    m['ci'], oa_ci = patch_boot(cms, m['f1_classes'])
    m['ci_type'] = f'patch bootstrap ({len(cms)} patches)'
    report(m, yt, yp, f'{name} | {cond}', 'pixels')
    add_row(name, cond, m, seed)
    rows[-1]['OA CI low'], rows[-1]['OA CI high'] = oa_ci
    CM_STORE[f'{name} || {cond} || {seed}'] = cms
    np.savez_compressed(f'{OUT}/patch_confusion_v5.npz', **CM_STORE)
''')

# ---- cell 17: prediction keeping one confusion matrix per patch ------------------------
put(17, S(17) + '''

@torch.no_grad()
def predict_patches_cm(model, patches, prep, key, masks):
    """v5: per-patch confusion matrices over the pixels each patch owns (see ownership())."""
    model.eval(); cms, k = [], 0
    for x, y in DataLoader(ChipDS(patches, prep, key), batch_size=max(1, BATCH * 2), num_workers=2):   # order preserved
        with torch.autocast(device_type='cuda', enabled=USE_AMP):
            pred = model(x.to(DEVICE)).argmax(1).cpu().numpy()
        y = y.numpy()
        for b in range(len(y)):
            m = (y[b] != IGNORE) & masks[k]; cms.append(cm_of(y[b][m], pred[b][m])); k += 1
    return np.stack(cms)
''')

# ---- cell 19: field-point bootstrap uses N_BOOT ------------------------------------------
rep(19, "m = summarise(yt, yp, k=2000, min_support=GT_MIN_POINTS, min_present=GT_MIN_POINTS, boot=True)",
        "m = summarise(yt, yp, k=2000, min_support=GT_MIN_POINTS, min_present=GT_MIN_POINTS, boot=True, n_boot=N_BOOT)")

# ---- cell 21: runners score through score_cms --------------------------------------------
rep(21, """CONDITIONS = [('PEI in-domain test', lambda: pei_test), ('PEI -> New Brunswick', lambda: nb), ('PEI -> Ontario', lambda: on)] if RUN_ACI_WINDOWS else []
""", """CONDITIONS = [('PEI in-domain test', lambda: pei_test), ('PEI -> New Brunswick', lambda: nb), ('PEI -> Ontario', lambda: on)] if RUN_ACI_WINDOWS else []
OWN = {cond: ownership(data()) for cond, data in CONDITIONS}          # v5
for cond, data in CONDITIONS:
    pl = data(); n_all = sum(int((p['y'] != IGNORE).sum()) for p in pl)
    n_once = sum(int(((p['y'] != IGNORE) & o).sum()) for p, o in zip(pl, OWN[cond]))
    print(f'v5 {cond}: {len(pl)} patches | labelled pixels counted before {n_all:,} -> each once {n_once:,}')
pd.DataFrame([{'Condition': c, 'k': k, 'tile': os.path.basename(p['tile']), 'i': p['i'], 'j': p['j'], 'xc': p['xc']}
              for c, d in CONDITIONS for k, p in enumerate(d())]).to_csv(f'{OUT}/patch_index_v5.csv', index=False)
""")
rep(21, """    for cond, data in CONDITIONS:
        yt, yp = predict_patches(model, data(), spec['prep'], spec['key'])
        m = summarise(yt, yp); report(m, yt, yp, f'{prefix}{name} | {cond}', 'pixels')
        add_row(name, prefix + cond, m, seed)
""", """    for cond, data in CONDITIONS:
        score_cms(name, prefix + cond, seed, predict_patches_cm(model, data(), spec['prep'], spec['key'], OWN[cond]))
""")
for fn in ('ae_pixels', 's2_pixels'):
    rep(21, f"""            yt, yp = [], []
            for p in data():
                Xp, ypp = {fn}(p); yt.append(ypp); yp.append(clf.predict(Xp))
            yt, yp = np.concatenate(yt), np.concatenate(yp)
            m = summarise(yt, yp); report(m, yt, yp, f'{{prefix}}{{name}} | {{cond}}', 'pixels')
            add_row(name, prefix + cond, m, seed)
""", f"""            cms = []
            for k, p in enumerate(data()):
                Xp, ypp = {fn}(p); keep = OWN[cond][k][p['y'] != IGNORE]
                cms.append(cm_of(ypp[keep], clf.predict(Xp[keep])) if keep.any() else np.zeros((N_CLASSES, N_CLASSES), np.int64))
            score_cms(name, prefix + cond, seed, np.stack(cms))
""")
# Tier-2 U-Net spec (same code as the conventional notebook)
rep(21, """if RUN_TERRAMIND:""", """if RUN_UNET_TIER2:    DL_SPECS.append(dict(name='U-Net (ResNet34, 6 bands x 4 steps)', build=lambda: UNetControl(N_FEAT),
                                             prep=fm_prep(FIT, 'flat'), key='x', reader=fm_reader))
if RUN_TERRAMIND:""")
rep(21, "        print('  loaded saved weights', saved, '(no training)')",
        "        print('  loaded saved weights', saved, '(no training)'); LOADED.append(f'{name} seed {seed}')")
rep(21, "def run_dl(spec, train_p, seed, prefix='', save=True, do_gt=True):",
        "LOADED = []   # v5: which models reused Mahdi's saved weights\ndef run_dl(spec, train_p, seed, prefix='', save=True, do_gt=True):")

# ---- cell 23: main loop only in main mode ----------------------------------------------
rep(23, "for seed in SEEDS:", "for seed in (SEEDS if MODE == 'main' else []):")
# ---- cell 25: label scarcity over 3 seeds (fix 3) ---------------------------------------
s = S(25)
s = s.replace("    for frac in SCARCITY_FRACS:\n        sub = random.Random(SEEDS[0])",
              "    for seed_s, frac in [(s_, f_) for s_ in SCARCITY_SEEDS for f_ in SCARCITY_FRACS]:\n        sub = random.Random(seed_s)")
assert 'seed_s' in s, 'scarcity loop'
s = s.replace("SEEDS[0]", "seed_s")
put(25, s)
# ---- cell 27: results with CI columns ---------------------------------------------------
rep(27, "res = pd.DataFrame(rows); res.to_csv(f'{OUT}/results_fm.csv', index=False)",
        "res = pd.DataFrame(rows); res.to_csv(f'{OUT}/results_fm.csv', index=False)\n"
        "print('v5: models that reused saved weights:', LOADED or 'none (all trained in this session)')\n"
        "ci_cols = [c for c in ['F1 CI low', 'F1 CI high', 'OA CI low', 'OA CI high'] if c in res]\n"
        "res.groupby(['Model', 'Condition'])[['Macro F1 (present)', 'Overall accuracy'] + ci_cols].agg(['mean', 'std']).to_csv(f'{OUT}/results_v5_with_ci.csv')")

cells[0]['source'] = ("# v5 (3 Dec 2026): Mahdi's v4 notebook + the 5 agreed fixes\n"
    "Changes only: (1) patch bootstrap 95% CI for every window result + per-patch confusion matrices saved; "
    "(2) every model scored at the PEI, NB and ON field points; (3) label scarcity over seeds 42, 43, 44; "
    "(4) overlapping PEI test patches now score each pixel once. Model code, split, training and metrics are unchanged.\n\n"
    "**Before running:** Add Input = the datasets this notebook used in v4, plus the Output of the v4 notebook runs "
    "(so saved `.pt` weights are reused). Accelerator = GPU. Run the first cell, restart the session, then Run All from cell 2.\n\n---\n\n"
    + S(0)).splitlines(keepends=True)

for mode in ('main', 'scarcity'):
    nb2 = copy.deepcopy(nb)
    for c in nb2['cells']:
        c['source'] = [l.replace('__MODE__', mode) for l in c['source']]
        if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
    p = outdir / f'kaggle_fixes_v5_{mode}.ipynb'
    p.write_text(json.dumps(nb2, indent=1)); print('wrote', p)
