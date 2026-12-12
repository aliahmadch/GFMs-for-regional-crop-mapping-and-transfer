"""
Rank test windows from the CSVs written by gee_scan_windows_export.js.
Usage:  python rank_windows.py scan_NB.csv scan_ON.csv        (counts are 90 m pixels, x9 -> 30 m)
Prints, per province: best 3 windows per class, the best 2- and 3-window combinations (non-overlapping),
and a FIXED_AOIS line for find_test_regions.py and an AOIS block for the GEE export scripts.
"""
import sys, itertools
import pandas as pd

W, H, MIN_PX, FACTOR, POOL = 0.7, 0.5, 20000, 9, 45
NAMES = ['Potatoes', 'Pasture', 'Barley', 'Corn', 'Wheat']


def overlap(a, b):
    return abs(a[0] - b[0]) < W - 1e-9 and abs(a[1] - b[1]) < H - 1e-9


def box(w):
    return [round(w[0], 2), round(w[1], 2), round(w[0] + W, 2), round(w[1] + H, 2)]


def show(t):
    return '  '.join(f'{NAMES[i]} {int(t[i])}' + ('(LOW)' if t[i] < MIN_PX else '') for i in range(5))


def best_combos(rows, k, top=3):
    pool = sorted(rows, key=lambda r: -sum(min(v, MIN_PX) for v in r[2]))[:POOL]
    res = []
    for combo in itertools.combinations(pool, k):
        if any(overlap(a, b) for a, b in itertools.combinations(combo, 2)):
            continue
        t = [sum(r[2][i] for r in combo) for i in range(5)]
        res.append((sum(v >= MIN_PX for v in t), min(t), combo, t))
    res.sort(key=lambda r: (-r[0], -r[1]))
    return res[:top]


for path in sys.argv[1:]:
    df = pd.read_csv(path)
    prov = df['prov'].iloc[0]
    rows = [(r.x0, r.y0, [getattr(r, f'c{i}') * FACTOR for i in range(5)]) for r in df.itertuples()]
    print(f'\n===== {prov}: {len(rows)} windows =====')
    for i in range(5):
        top = sorted(rows, key=lambda r: -r[2][i])[:3]
        print(f'best for {NAMES[i]:9s}: ' + '   '.join(f'{box(r)} = {int(r[2][i])}' for r in top))
    best = None
    for k in (2, 3):
        for n, (good, mn, combo, t) in enumerate(best_combos(rows, k), 1):
            print(f'{k}-window combo #{n}: {" + ".join(str(box(r)) for r in combo)}\n      {show(t)}')
            if n == 1 and (best is None or good > best[0]): best = (good, combo)
    if best:
        print(f'\nFIXED_AOIS entry:  \'{prov}\': {[box(r) for r in best[1]]},')
        print('GEE AOIS lines:')
        for j, r in enumerate(best[1]):
            b = box(r)
            print(f'  {prov}_{"ABC"[j]}: ee.Geometry.Rectangle([{b[0]}, {b[1]}, {b[2]}, {b[3]}]),')
