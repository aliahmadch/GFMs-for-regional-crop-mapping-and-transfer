"""Builds kaggle_fixes_v5_all.ipynb, the single notebook used for the final (v5) runs.
"""
import json, sys, re
from pathlib import Path
kd = Path(sys.argv[1])
nb = json.loads((kd / 'kaggle_fixes_v5_main.ipynb').read_text())
cells = nb['cells']
code = []
for c in cells[2:]:
    if c['cell_type'] != 'code': continue
    s = ''.join(c['source'])
    s = '\n'.join(l for l in s.splitlines() if not l.lstrip().startswith(('%', '!')))
    code.append(s)
script = 'import sys\n' + '\n\n'.join(code)
assert script.count("MODE = 'main'") == 1
script = script.replace("MODE = 'main'", "MODE = sys.argv[1] if len(sys.argv) > 1 else 'main'")
assert script.count("OUT = '/kaggle/working'") == 1
script = script.replace("OUT = '/kaggle/working'", "OUT = f'/kaggle/working/out_{sys.argv[1] if len(sys.argv) > 1 else \"main\"}'\nos.makedirs(OUT, exist_ok=True)")
anchor = "print('v5 MODE =', MODE)\n"
assert script.count(anchor) == 1
script = script.replace(anchor, anchor + "if MODE == 'download':\n    print('v5: tiles ready in', DATA_DIR, len(glob.glob(DATA_DIR + '/*.tif')), 'files'); sys.exit(0)\n")
assert 'display(' not in script
md = ("# v5 run (4 Dec 2026): Mahdi's v4 foundation-model notebook + the 5 agreed fixes\n\n"
      "Runs unattended (Save Version > Save & Run All). Needs: Accelerator GPU (T4 x2 best), Internet on, "
      "secret `GDRIVE_SA_KEY` attached, datasets `PEI_ground_truth_2020_features_FULL` and `Test_Ground_Data_2020_AE_Prithwi`.\n\n"
      "Outputs: `out_main/` (12 models x 3 seeds, patch-bootstrap CIs, field points) and `out_scarcity/` (10/25/50% x 3 seeds); logs `main.log`, `scarcity.log`.")
launcher = r'''import subprocess, os, time
n_gpu = len([l for l in subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.splitlines() if l.startswith('GPU')])
print('GPUs:', n_gpu)
def start(mode, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1')
    return subprocess.Popen(['python', '/kaggle/working/v5.py', mode], env=env,
                            stdout=open(f'/kaggle/working/{mode}.log', 'w'), stderr=subprocess.STDOUT)
jobs = [('main', 0), ('scarcity', 1 if n_gpu > 1 else 0)]
if n_gpu > 1:
    procs = {m: start(m, g) for m, g in jobs}
else:
    procs = {}
    for m, g in jobs:
        procs[m] = start(m, g); procs[m].wait()
t0 = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    for m in procs:
        tail = open(f'/kaggle/working/{m}.log').read().splitlines()[-2:]
        print(f'[{(time.time()-t0)/3600:.1f} h] {m}:', ' | '.join(tail)[:300], flush=True)
for m, p in procs.items():
    print(f'\n===== {m}: exit code {p.returncode} =====')
    print('\n'.join(open(f'/kaggle/working/{m}.log').read().splitlines()[-60:]))
'''
cells2 = [
    {'cell_type': 'markdown', 'metadata': {}, 'source': md},
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
     'source': "%pip install -q terratorch segmentation-models-pytorch rasterio"},
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
     'source': "%%writefile /kaggle/working/v5.py\n" + script},
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
     'source': "!python /kaggle/working/v5.py download"},
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': launcher},
]
nb2 = {'cells': cells2, 'metadata': nb['metadata'], 'nbformat': 4, 'nbformat_minor': 4}
(kd / 'kaggle_fixes_v5_all.ipynb').write_text(json.dumps(nb2, indent=1))
(kd / 'v5.py').write_text(script)
print('script lines', script.count('\n'), 'bytes', len(script))
