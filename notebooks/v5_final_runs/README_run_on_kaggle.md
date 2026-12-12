# Kaggle v5 runs (the 5 agreed fixes)

## Used for the actual run (4 Dec 2026): `kaggle_fixes_v5_all.ipynb`
Built by `make_v5_all.py`; the analysis code is `v5.py` (written to disk by cell 2 and run as a fresh Python process, so no kernel restart is needed).
Runs unattended with Save Version > Save & Run All. Cells: install, write `v5.py`, `python v5.py download` (Drive tiles via secret `GDRIVE_SA_KEY`), then main and scarcity together (one per GPU on T4 x2, else one after the other). Logs: `main.log`, `scarcity.log`; results in `out_main/` and `out_scarcity/`.
Running in Mahdi's account as notebook `notebook8d006d4079`, Version 1 "v5 fixes: main + scarcity", GPU T4 x2, Internet on, inputs `PEI_ground_truth_2020_features_FULL` and `Test_Ground_Data_2020_AE_Prithwi`.

The two separate notebooks below are the earlier manual route and are kept for reference.

Two notebooks, both built from Mahdi's `kaggle_foundation_models_v4.ipynb` by `make_v5.py`.
Model code, PEI split, training settings and metrics are unchanged.

| Notebook | What it does | Fixes |
|---|---|---|
| `kaggle_fixes_v5_main.ipynb` | all 12 models x seeds 42, 43, 44; windows + field points | 1 patch-bootstrap 95% CI, 2 every model at PEI/NB/ON field points, 4 each PEI test pixel scored once |
| `kaggle_fixes_v5_scarcity.ipynb` | 10 / 25 / 50% of training patches x seeds 42, 43, 44 (Tier 3 + its two U-Net controls) | 3 |

## Steps (in Mahdi's Kaggle account)
1. Kaggle > Create > New Notebook > File > Import Notebook > upload `kaggle_fixes_v5_main.ipynb`.
2. **Add Input**: the same datasets the v4 foundation notebook uses (fm tiles, AlphaEarth tiles, the three ground-truth CSVs). Open the v4 notebook's Input panel to see them.
   Also add **Notebook Output** of the v4 foundation and conventional notebooks, so saved `.pt` weights are reused (faster, same models). If they are not available, the notebook trains fresh.
3. Settings: Accelerator = GPU, Internet = On.
4. Run cell 1 (install). Then Run > Restart session. Then run from cell 2 to the end ("Run all below" from cell 2). Keep the tab open.
5. When it finishes, open Output and download everything (`results_fm.csv`, `results_v5_with_ci.csv`, `results_fieldpoints_summary.csv`, `patch_confusion_v5.npz`, `patch_index_v5.csv`, recall CSV).
   Put them in `results/kaggle_v5_logs_and_outputs/outputs_main/`.
6. Repeat with `kaggle_fixes_v5_scarcity.ipynb` (step 2 data only, no weights needed) into `results/kaggle_v5_logs_and_outputs/outputs_scarcity/`. The two can run at the same time.

Rough time: main about 1 h per seed if it trains (less if saved weights load); scarcity about 2-3 h.
