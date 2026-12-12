"""
Find test regions (AOIs) in New Brunswick and Ontario with enough samples of ALL five classes
=========================================================================================
Why: the current NB box (around Moncton) is 93% pasture; it holds 0 potato and 0 wheat
ground-truth points and only ~900 potato / ~400 wheat ACI pixels. Ontario has only 115
ground-truth points inside the tiles. Per-class scores there are noise.

What this does (run on Kaggle with Internet = On, or locally: pip install requests pandas numpy):
  1. Downloads every 2020 AAFC ground-truth point inside a search box per province.
  2. Maps the crop names to the 5 study classes (prints the mapping so you can check it).
  3. Slides a window (default 0.7 deg x 0.5 deg, about 55 x 55 km = ~64 patches of 224 px)
     over the province and counts the points of each class inside every window.
  4. Picks the best window per province, plus a second non-overlapping window if it raises
     the weakest class (two windows are exported as NB_A / NB_B; the notebook pools them).
  5. Writes:
       candidate_windows.csv                       all windows with per-class counts
       selected_aois.json + a JS block to paste    into the three GEE export scripts
       NB_ground_truth_2020_points.csv             points inside the chosen windows
       ON_ground_truth_2020_points.csv             (the notebook reads these directly)

Then run gee_check_test_aois.js to confirm the ACI pixel counts per class in the chosen windows.
"""
import json, re, time
import numpy as np, pandas as pd, requests

BASE = ('https://services.arcgis.com/lGOekm0RsNxYnT3j/ArcGIS/rest/services/'
        'annual_crop_inventory_ground_truth_data/FeatureServer/0/query')
YEAR = 2020
SEARCH = {                                   # agricultural part of each province (xmin, ymin, xmax, ymax)
    'NB': (-68.0, 45.0, -64.0, 48.1),
    'ON': (-83.2, 41.9, -74.3, 46.3),
}
WIN_W, WIN_H, STEP = 0.7, 0.5, 0.1           # window size and sliding step in degrees
MIN_GT = 30                                  # a class "counts" in a window if it has >= this many points
MAX_WINDOWS = 2                              # per province
# If you already know the windows (e.g. from gee_scan_windows.js), put them here and the search is skipped:
# the script then only writes the ground-truth points that fall inside them, per province.
FIXED_AOIS = {'NB': [[-65.55, 45.75, -64.85, 46.25], [-64.85, 45.75, -64.15, 46.25]], 'ON': [[-80.4, 43.9, -79.7, 44.4], [-81.45, 44.15, -80.75, 44.65]]}
CROP = {177: 'Potatoes', 122: 'Pasture and Forages', 133: 'Barley', 147: 'Corn for Grain', 140: 'Wheat'}
CODES = list(CROP)


def to_class(name):
    """AAFC LANDNAME -> study class code (None = not one of the 5 classes)."""
    n = str(name).lower()
    if 'potato' in n: return 177
    if 'barley' in n: return 133
    if 'wheat' in n and 'buck' not in n: return 140          # spring AND winter wheat (ACI 145/146 -> class Wheat)
    if n.startswith('corn') and 'sweet' not in n: return 147
    if re.search(r'pasture|forage|hay|clover|timothy|alfalfa', n): return 122
    return None


def fetch(bbox, page=2000):
    year_where = f"DATE_COLL >= DATE '{YEAR}-01-01' AND DATE_COLL < DATE '{YEAR + 1}-01-01'"
    for where in [year_where, '1=1']:                          # server-side year filter, else filter locally
        feats, off = [], 0
        try:
            while True:
                r = requests.get(BASE, timeout=120, params={
                    'where': where, 'outFields': 'LANDNAME,DATE_COLL', 'returnGeometry': 'true',
                    'geometry': ','.join(map(str, bbox)), 'geometryType': 'esriGeometryEnvelope',
                    'inSR': 4326, 'outSR': 4326, 'spatialRel': 'esriSpatialRelIntersects', 'f': 'geojson',
                    'resultOffset': off, 'resultRecordCount': page})
                r.raise_for_status(); j = r.json()
                if 'error' in j: raise RuntimeError(j['error'])
                got = j.get('features', []); feats += got
                print(f'   {len(feats)} points so far');
                if len(got) < page: break
                off += page; time.sleep(0.2)
            print(f'  filter used: {where}')
            return feats
        except Exception as e:
            print(f'  query with "{where}" failed ({e}); trying without the server-side year filter')
    raise RuntimeError('ground-truth service did not answer')


rows = []
for prov, bbox in SEARCH.items():
    print(f'\nDownloading {prov} ground truth ...')
    for f in fetch(bbox):
        p, g = f.get('properties', {}), f.get('geometry') or {}
        if g.get('coordinates') is None: continue
        rows.append({'prov': prov, 'longitude': g['coordinates'][0], 'latitude': g['coordinates'][1],
                     'LANDNAME': p.get('LANDNAME'), 'DATE_COLL': p.get('DATE_COLL')})
gt = pd.DataFrame(rows)
gt['date'] = pd.to_datetime(gt['DATE_COLL'], unit='ms', errors='coerce')
gt = gt[gt['date'].dt.year == YEAR].copy()
gt['crop_class'] = gt['LANDNAME'].map(to_class)

print('\nLANDNAME -> class mapping (CHECK THIS; edit to_class() if something is wrong):')
mt = gt.groupby(['LANDNAME']).agg(n=('LANDNAME', 'size'), cls=('crop_class', 'first')).sort_values('n', ascending=False)
mt['class'] = mt['cls'].map(CROP).fillna('-- excluded --')
print(mt[['n', 'class']].head(60).to_string())

gt = gt.dropna(subset=['crop_class']).copy(); gt['crop_class'] = gt['crop_class'].astype(int)
print('\n2020 points in the 5 classes, whole search box:')
print(pd.crosstab(gt['prov'], gt['crop_class'].map(CROP)).to_string())


if FIXED_AOIS:
    for prov, wl in FIXED_AOIS.items():
        pts = gt[gt['prov'] == prov]; keep = np.zeros(len(pts), bool)
        for x0, y0, x1, y1 in wl:
            m = (pts['longitude'].values >= x0) & (pts['longitude'].values < x1) & (pts['latitude'].values >= y0) & (pts['latitude'].values < y1)
            keep |= m; c = pts['crop_class'].values[m]
            print(f'{prov} [{x0}, {y0}, {x1}, {y1}]: ' + ', '.join(f'{CROP[k]} {(c == k).sum()}' for k in CODES))
        out = pts[keep]
        print(f'{prov} pooled: ' + ', '.join(f'{CROP[k]} {(out["crop_class"] == k).sum()}' for k in CODES))
        out[['longitude', 'latitude', 'crop_class', 'LANDNAME']].to_csv(f'{prov}_ground_truth_{YEAR}_points.csv', index=False)
        print(f'wrote {prov}_ground_truth_{YEAR}_points.csv ({len(out)} points)')
    raise SystemExit

def window_counts(pts, x, y):
    m = (pts['longitude'].values >= x) & (pts['longitude'].values < x + WIN_W) & \
        (pts['latitude'].values >= y) & (pts['latitude'].values < y + WIN_H)
    c = pts['crop_class'].values[m]
    return np.array([(c == k).sum() for k in CODES])


def key(c):   # rank: classes with >= MIN_GT points, then the weakest class, then the total
    return (int((c >= MIN_GT).sum()), int(c.min()), int(c.sum()))


def overlaps(a, b):
    return not (a[0] + WIN_W <= b[0] or b[0] + WIN_W <= a[0] or a[1] + WIN_H <= b[1] or b[1] + WIN_H <= a[1])


cands, selected = [], {}
for prov, (x0, y0, x1, y1) in SEARCH.items():
    pts = gt[gt['prov'] == prov]
    wins = []
    for x in np.arange(x0, x1 - WIN_W + 1e-9, STEP):
        for y in np.arange(y0, y1 - WIN_H + 1e-9, STEP):
            c = window_counts(pts, x, y)
            if c.sum() == 0: continue
            wins.append((round(float(x), 2), round(float(y), 2), c))
            cands.append({'prov': prov, 'xmin': round(float(x), 2), 'ymin': round(float(y), 2),
                          'xmax': round(float(x + WIN_W), 2), 'ymax': round(float(y + WIN_H), 2),
                          **{CROP[k]: int(v) for k, v in zip(CODES, c)}, 'classes>=MIN': int((c >= MIN_GT).sum())})
    wins.sort(key=lambda w: key(w[2]), reverse=True)
    pick, total = [wins[0]], wins[0][2].copy()
    while len(pick) < MAX_WINDOWS:
        best = max((w for w in wins if not any(overlaps(w, p) for p in pick)),
                   key=lambda w: key(total + w[2]), default=None)
        if best is None or key(total + best[2]) <= key(total) or (total + best[2]).min() <= total.min():
            break                                              # a second window must raise the weakest class
        pick.append(best); total = total + best[2]
    selected[prov] = pick
    print(f'\n{prov}: top 8 windows (xmin, ymin, xmax, ymax) and 2020 ground-truth points per class')
    for x, y, c in wins[:8]:
        print(f'   [{x:.2f}, {y:.2f}, {x + WIN_W:.2f}, {y + WIN_H:.2f}]  ' +
              '  '.join(f'{CROP[k][:7]}={v}' for k, v in zip(CODES, c)))
    print(f'{prov}: SELECTED {len(pick)} window(s), pooled counts: ' +
          ', '.join(f'{CROP[k]} {v}' for k, v in zip(CODES, total)))
    weak = [CROP[k] for k, v in zip(CODES, total) if v < MIN_GT]
    if weak: print(f'   !! still under {MIN_GT} points: {weak}. That crop is rare in {prov} in {YEAR}; '
                   f'report its scores as indicative only, or widen SEARCH / WIN_W / WIN_H.')

pd.DataFrame(cands).to_csv('candidate_windows.csv', index=False)

aois = {}
for prov, pick in selected.items():
    for i, (x, y, _) in enumerate(pick):
        aois[f'{prov}_{"AB"[i]}'] = [x, y, round(x + WIN_W, 2), round(y + WIN_H, 2)]
json.dump(aois, open('selected_aois.json', 'w'), indent=1)

for prov, pick in selected.items():
    pts = gt[gt['prov'] == prov]
    keep = np.zeros(len(pts), bool)
    for x, y, _ in pick:
        keep |= (pts['longitude'].values >= x) & (pts['longitude'].values < x + WIN_W) & \
                (pts['latitude'].values >= y) & (pts['latitude'].values < y + WIN_H)
    pts[keep][['longitude', 'latitude', 'crop_class', 'LANDNAME']].to_csv(f'{prov}_ground_truth_{YEAR}_points.csv', index=False)
    print(f'wrote {prov}_ground_truth_{YEAR}_points.csv ({keep.sum()} points)')

print('\n================ paste this into the GEE scripts (replace the AOIS block) ================')
print('var AOIS = {')
for k, b in aois.items():
    print(f"  {k}: ee.Geometry.Rectangle([{b[0]}, {b[1]}, {b[2]}, {b[3]}]),")
print('};')
