# Fig 6 prediction maps: Kaggle run v6 (5 Dec 2026, )

**What it does:** makes wall-to-wall class maps of the Ontario and New Brunswick test windows for all 12 models. The maps use seed 42, and they come from the **same models as the paper (v5)**.

- **No deep model is retrained.** The weights the v5 run saved are loaded.
- **The 4 RF/XGBoost models are re-trained exactly as in v5.** The v5 run did not save them; they use the same balanced sample and seed.
- **Each model is checked against v5.** It is scored again on the ON and NB windows and compared with v5 in `maps_check_vs_v5.csv`. Deep models and RF should match exactly. XGBoost on GPU may differ in the last decimals.

## Steps for Mahdi (Kaggle)

1. Kaggle > Create > New Notebook > File > Import Notebook > upload `kaggle_maps_v6.ipynb`.
2. Add Input:
   - the same two datasets as the v5 run: `PEI_ground_truth_2020_features_FULL` and `Test_Ground_Data_2020_AE_Prithwi`;
   - **Notebook Output** > `notebook8d006d4079`, **Version 1** (the v5 run "v5 fixes: main + scarcity"). This holds the saved weights and `patch_confusion_v5.npz`.
3. Settings: Accelerator = GPU (T4 is enough), Internet = On. Add-ons > Secrets: attach `GDRIVE_SA_KEY`, the same as v5.
4. Save Version > Save & Run All. It runs on its own (no restart needed).
5. When it finishes, open Output and download:
   - `P03_fig6_maps_v6.zip`
   - `maps.log`
   - `out_maps/maps_check_vs_v5.csv`
   Put them in `results/prediction_maps/` (the map tiles are in the repository Release).

**Expected time:** about 1 to 1.5 h. The tile download, patch building and RF/XGBoost re-training take most of it; map inference itself is short.

**Expected output:**
- About 192 maps (12 models × 16 window tiles: ON_A, ON_B, NB_A, NB_B, each in 4 pieces), plus 16 ACI reference rasters. All are uint8 GeoTIFFs: 0 to 4 = Potatoes, Pasture and Forages, Barley, Corn for Grain, Wheat; 255 = no valid input.
- A SHA-256 manifest.
- A zip of roughly 50 to 300 MB.

**If something fails:**
- **Log says "no saved v5 weights":** the v5 notebook output is not attached, or it is a different version. The model is then skipped, never retrained.
- **TerraMind fails to build:** it is marked optional and skipped. The other models still finish.

## Files
- `make_v6_maps.py`: the builder. It takes v5.py unchanged up to its training loop and adds the map code. Rebuild with `python3 make_v6_maps.py "../Kaggle_v5/v5.py" .`
- `v6_maps.py`: the script the notebook writes to `/kaggle/working/v6_maps.py`.
- `kaggle_maps_v6.ipynb`: the notebook to upload.
