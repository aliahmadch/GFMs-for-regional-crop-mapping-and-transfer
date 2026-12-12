"""Builds the v6 notebook that writes the prediction maps of the final (v5) models for the test windows.
"""
import json, sys
from pathlib import Path
v5_path, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
v5 = v5_path.read_text()

cut = "for seed in (SEEDS if MODE == 'main' else []):"
assert v5.count(cut) == 1, "v5.py changed: training-loop anchor not found"
head = v5[:v5.index(cut)]
assert "def run_ae_classical" in head and "def run_s2_classical" in head and "DL_SPECS" in head

MAPS = r'''
# ===================== v6 (5 Dec 2026): prediction maps for Fig 6 =====================
# Everything above is v5.py unchanged. Nothing below trains a deep model.
import shutil, hashlib
assert MODE == 'maps', "run as: python v6_maps.py maps"
MAP_SEED = 42                       # the maps show seed 42; the paper's numbers are means over 42-44
MAP_REGIONS = ['ON', 'NB']          # add 'PEI' to map the PEI tiles as well (slower)
MAP_DIR = f'{OUT}/maps'; os.makedirs(MAP_DIR, exist_ok=True)
MAP_TILES = [t for r in MAP_REGIONS for t in files[r]]
CHECK_CONDS = [c for c, _ in CONDITIONS if c != 'PEI in-domain test']
print('v6 maps: tiles', [os.path.basename(t) for t in MAP_TILES])

hits = (sorted(glob.glob('/kaggle/input/**/out_main/patch_confusion_v5.npz', recursive=True))
        or sorted(glob.glob('/kaggle/input/**/patch_confusion_v5.npz', recursive=True)))
V5CM = np.load(hits[0]) if hits else None
print('v5 confusion matrices:', hits[0] if hits else '!! NOT FOUND - attach the v5 notebook output (notebook8d006d4079, Version 1)')

CHECK, MISSING = [], []
def check(name, cms_now):
    for cond, cm in cms_now.items():
        yt, yp = cm_to_labels(cm.sum(0)); m = summarise(yt, yp)
        r = {'Model': name, 'Condition': cond, 'Seed': MAP_SEED, 'Macro F1 now': m['f1_present'], 'OA now': m['acc']}
        key = f'{name} || {cond} || {MAP_SEED}'
        if V5CM is not None and key in V5CM.files:
            old = V5CM[key]; yt0, yp0 = cm_to_labels(old.sum(0)); m0 = summarise(yt0, yp0)
            r.update({'Macro F1 v5': m0['f1_present'], 'OA v5': m0['acc'], 'abs diff Macro F1': abs(m['f1_present'] - m0['f1_present']),
                      'identical confusion matrices': bool(old.shape == cm.shape and np.array_equal(old, cm))})
        else:
            r['identical confusion matrices'] = 'v5 matrix not found'
        CHECK.append(r); pd.DataFrame(CHECK).to_csv(f'{OUT}/maps_check_vs_v5.csv', index=False)
        print('  check vs v5 |', cond, '|', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('Model', 'Condition', 'Seed')}, flush=True)

def write_raster(path, arr, ref_tif, tags):
    with rasterio.open(ref_tif) as s:
        prof = dict(driver='GTiff', height=s.height, width=s.width, count=1, dtype='uint8', crs=s.crs, transform=s.transform,
                    nodata=255, compress='deflate', tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, 'w', **prof) as d:
        d.write(arr.astype(np.uint8), 1); d.update_tags(**{k: str(v) for k, v in tags.items()})

def tile_stub(tif): return os.path.basename(tif).replace('_fm_stack_2020-', '_').replace('.tif', '')

# common valid mask (valid Sentinel-2 AND AlphaEarth input) + ACI reference, written once per tile
VALID = {}
for tif in MAP_TILES:
    with rasterio.open(tif) as s: X, lab = read_features(s)
    v = np.isfinite(X).all(0)
    if RUN_ALPHAEARTH:
        with rasterio.open(ae_twin(tif)) as s: a = to_ae_int8(s.read(list(range(1, N_EMB + 1))))
        v &= (a != AE_NODATA).all(0); del a
    VALID[tif] = v
    ref = np.where(v & (lab < N_CLASSES), lab, 255)
    write_raster(f'{MAP_DIR}/ref__ACI_2020__{tile_stub(tif)}.tif', ref, tif, {'layer': 'AAFC ACI 2020 label (5 study crops)', 'classes': json.dumps(CLASS_NAMES)})
    print(f'  {tile_stub(tif)}: {v.mean():.1%} valid pixels', flush=True)
    del X, lab; gc.collect()

def save_map(name, tif, pred):
    out_ = np.where(VALID[tif], pred, 255)
    write_raster(f'{MAP_DIR}/pred__{safe(name)}__seed{MAP_SEED}__{tile_stub(tif)}.tif', out_, tif,
                 {'model': name, 'seed': MAP_SEED, 'classes': json.dumps(CLASS_NAMES), 'nodata': '255 = no valid input'})

# ---- deep models: saved v5 weights only ----
for spec in DL_SPECS:
    name = spec['name']; print(f'\n{"=" * 78}\nv6 maps | {name} | seed {MAP_SEED}\n{"=" * 78}', flush=True)
    saved = find_saved(name, MAP_SEED)
    if not saved:
        print(f'!! no saved v5 weights for {name} (seed {MAP_SEED}) - skipped, NOT retrained'); MISSING.append(name); continue
    try:
        set_seed(MAP_SEED); model = spec['build']()
        model.load_state_dict(torch.load(saved, map_location='cpu')); model.to(DEVICE)
        print('  loaded', saved)
        check(name, {c: predict_patches_cm(model, d(), spec['prep'], spec['key'], OWN[c]) for c, d in CONDITIONS if c in CHECK_CONDS})
        for tif in MAP_TILES:
            save_map(name, tif, predict_tile(model, spec['prep'], spec['reader'](tif)))
        print('  maps written', flush=True)
    except Exception as e:
        if not spec.get('optional'): raise
        print(f'!! {name} failed: {e!r}'); MISSING.append(name)
    model = None; gc.collect(); torch.cuda.empty_cache()

# ---- pixel-wise RF / XGBoost: re-trained exactly as in v5 (same balanced sample, same seed) ----
def predict_full(clf, feats, valid, fill=None, chunk=1_000_000):
    C, H, W = feats.shape; out_ = np.full(H * W, 255, np.uint8); idx = np.flatnonzero(valid.ravel()); F2 = feats.reshape(C, -1)
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]; Xc = F2[:, ii].T
        Xc = np.nan_to_num(Xc, nan=0.0) if fill is None else np.where(np.isfinite(Xc), Xc, fill)
        out_[ii] = clf.predict(Xc).astype(np.uint8)
    return out_.reshape(H, W)

def classical(space):
    global S2_FILL
    if space == 'AlphaEarth':
        X, y = ae_train_sample(pei_train, AE_PIX_PER_CLASS, MAP_SEED); pix = ae_pixels; prefix_name = 'AlphaEarth 2020 + '
    else:
        f = np.concatenate([s2_features(p['x'])[:, ::8, ::8].reshape(T_STEPS * N_BANDS + 2 * T_STEPS, -1) for p in pei_train[:60]], axis=1)
        S2_FILL = np.nanmedian(np.where(np.isfinite(f), f, np.nan), axis=1).astype(np.float32)
        X, y = ae_train_sample(pei_train, AE_PIX_PER_CLASS, MAP_SEED, pix=s2_pixels); pix = s2_pixels
        prefix_name = 'Sentinel-2 (24 bands + NDVI/NDWI) + '
    for kind in ['RandomForest', 'XGBoost']:
        name = prefix_name + kind; print(f'\n{"=" * 78}\nv6 maps | {name} | seed {MAP_SEED} (re-trained as in v5)\n{"=" * 78}', flush=True)
        clf = ae_make(kind, MAP_SEED).fit(X, y)
        cms_now = {}
        for c, d in CONDITIONS:
            if c not in CHECK_CONDS: continue
            cms = []
            for k, p in enumerate(d()):
                Xp, ypp = pix(p); keep = OWN[c][k][p['y'] != IGNORE]
                cms.append(cm_of(ypp[keep], clf.predict(Xp[keep])) if keep.any() else np.zeros((N_CLASSES, N_CLASSES), np.int64))
            cms_now[c] = np.stack(cms)
        check(name, cms_now)
        for tif in MAP_TILES:
            if space == 'AlphaEarth':
                with rasterio.open(ae_twin(tif)) as s: feats = ae_decode(to_ae_int8(s.read(list(range(1, N_EMB + 1)))))
                pred = predict_full(clf, feats, VALID[tif])
            else:
                feats = s2_features(fm_reader(tif)); pred = predict_full(clf, feats, VALID[tif], fill=S2_FILL)
            save_map(name, tif, pred); del feats; gc.collect()
        print('  maps written', flush=True)
        del clf; gc.collect()

if RUN_ALPHAEARTH and RUN_AE_CLASSICAL: classical('AlphaEarth')
if RUN_S2_CLASSICAL: classical('Sentinel-2')

# ---- package ----
chk = pd.DataFrame(CHECK); chk.to_csv(f'{OUT}/maps_check_vs_v5.csv', index=False)
print('\n' + '=' * 30 + ' CHECK: maps come from the paper models (v5, seed 42) ' + '=' * 30)
print(chk.round(4).to_string())
print('models without maps:', MISSING or 'none')
shutil.copy(f'{OUT}/maps_check_vs_v5.csv', f'{MAP_DIR}/maps_check_vs_v5.csv')
with open(f'{MAP_DIR}/MANIFEST_v6_maps.csv', 'w') as fh:
    fh.write('file,bytes,sha256\n')
    for p in sorted(glob.glob(f'{MAP_DIR}/*')):
        if p.endswith('MANIFEST_v6_maps.csv'): continue
        fh.write(f'{os.path.basename(p)},{os.path.getsize(p)},{hashlib.sha256(open(p, "rb").read()).hexdigest()}\n')
z = shutil.make_archive('/kaggle/working/P03_fig6_maps_v6', 'zip', MAP_DIR)
print('v6 maps done ->', z, f'{os.path.getsize(z) / 1e6:.1f} MB')
'''
script = head + MAPS
(out / 'v6_maps.py').write_text(script)

md = ("# v6 run (5 Dec 2026): prediction maps for Fig 6, from the v5 paper models\n\n"
      "No deep model is trained: the v5 run's saved weights (seed 42) are loaded, and the four RF/XGBoost models are re-trained "
      "exactly as in v5. Every model is re-scored on the Ontario and New Brunswick windows and compared with v5 "
      "(`maps_check_vs_v5.csv`).\n\n"
      "Needs: Accelerator GPU (T4), Internet on, secret `GDRIVE_SA_KEY`, datasets `PEI_ground_truth_2020_features_FULL` and "
      "`Test_Ground_Data_2020_AE_Prithwi`, and **Notebook Output of `notebook8d006d4079` (Version 1, the v5 run)**.\n\n"
      "Run with Save Version > Save & Run All. Result: `/kaggle/working/P03_fig6_maps_v6.zip` (download it from Output).")
runner = r'''import subprocess, os, time
env = dict(os.environ, PYTHONUNBUFFERED='1')
p = subprocess.Popen(['python', '/kaggle/working/v6_maps.py', 'maps'], env=env,
                     stdout=open('/kaggle/working/maps.log', 'w'), stderr=subprocess.STDOUT)
t0 = time.time()
while p.poll() is None:
    time.sleep(300)
    tail = open('/kaggle/working/maps.log').read().splitlines()[-2:]
    print(f'[{(time.time()-t0)/3600:.1f} h]', ' | '.join(tail)[:300], flush=True)
print(f'\n===== maps: exit code {p.returncode} =====')
print('\n'.join(open('/kaggle/working/maps.log').read().splitlines()[-80:]))
'''
cells = [
    {'cell_type': 'markdown', 'metadata': {}, 'source': md},
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
     'source': "%pip install -q terratorch segmentation-models-pytorch rasterio"},
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
     'source': "%%writefile /kaggle/working/v6_maps.py\n" + script},
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
     'source': "!python /kaggle/working/v6_maps.py download"},
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': runner},
]
nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
      'nbformat': 4, 'nbformat_minor': 4}
(out / 'kaggle_maps_v6.ipynb').write_text(json.dumps(nb, indent=1))
print('v6 script:', script.count('\n'), 'lines; v5 part unchanged:', script.startswith(head))
