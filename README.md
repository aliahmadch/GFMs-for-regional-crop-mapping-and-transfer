# Earth observation foundation models for cross-regional crop-type mapping

Code, result tables and figure scripts for a study that trains crop-type classifiers on Prince Edward Island
(PEI), Canada, and applies them without retraining to New Brunswick (NB) and southern Ontario (ON), for the
2020 growing season.

Authors: Ali Ahmad (University of Prince Edward Island) and Muhammad Mahdi (National University of Sciences and
Technology, Islamabad). The paper has not been published yet; its reference will be added here when it is.

## Study in brief

- **Labels:** 2020 Annual Crop Inventory (ACI) of Agriculture and Agri-Food Canada; five crop classes.
- **Inputs:** Sentinel-2 composites (6 bands x 4 dates) and the AlphaEarth Foundations annual embedding
  (64 bands), both exported from Google Earth Engine on the same 10 m grid.
- **Models (12):** Random Forest and XGBoost; U-Net and SegFormer; Prithvi-EO-2.0 (frozen and fine-tuned) and
  TerraMind; AlphaEarth embeddings with Random Forest, XGBoost and U-Net heads; and two U-Net controls
  (24-channel and single-date).
- **Testing:** two windows each in NB and ON, scored against the ACI, plus AAFC field-survey points; Macro F1
  with patch-level bootstrap 95% intervals; three seeds (42, 43, 44).
- **Extra analyses:** label scarcity (10, 25, 50 and 100% of training patches), feature-space domain shift,
  shift versus accuracy loss, and a label-leakage check for AlphaEarth.

## Repository layout

| Folder | Contents |
|---|---|
| `gee/` | Earth Engine scripts: test-window search and checks, Sentinel-2 and AlphaEarth exports, Fig. 1 base maps |
| `notebooks/v4_three_tiers/` | Kaggle notebooks for the three model tiers (classical, convolutional, foundation models) |
| `notebooks/v5_final_runs/` | Notebook and code of the final runs used in the paper (`kaggle_fixes_v5_all.ipynb`, `v5.py`) |
| `notebooks/v6_prediction_maps/` | Notebook that writes the prediction maps of the final models for the test windows |
| `analysis/label_leakage/` | Label-leakage check (random forests on Sentinel-2 vs AlphaEarth at field points) and its control |
| `analysis/shift_vs_drop/` | Relation between feature-space shift and per-crop accuracy loss |
| `results/` | Final result tables: per run, per class, summaries over seeds, label scarcity, Tables 3-6 |
| `results/v5/raw/`, `results/v4/raw/` | Raw outputs of the final (v5) runs and of the earlier v4 runs |
| `results/kaggle_v5_logs_and_outputs/` | Logs and outputs of the final Kaggle runs |
| `results/label_leakage/`, `results/shift_vs_drop/` | Outputs of the two analyses |
| `results/prediction_maps/` | Manifest of the prediction-map tiles and their check against the v5 scores |
| `figures/` | One folder per figure with the script that draws it and its input data; shared style in `figures/_style/` |
| `data/test_windows/` | Outlines of the four test windows |

Figure folders are named by their number in the paper (`Fig01` ... `Fig15`, `FigS1`, `FigS2`).

## Files in the Release

Large files are attached to the repository Release rather than stored in the repository:

| File | Contents | Unzip into |
|---|---|---|
| `training_samples_PEI_2020.zip` | PEI training samples (features and ACI labels) | `data/training/` |
| `prediction_maps_v6.zip` | Prediction-map tiles of the 12 models for the four test windows | `results/prediction_maps/P03_fig6_maps_v6/` |
| `figure1_inputs.zip` | Base rasters and boundaries for Fig. 1 | `figures/Fig01_study_area/data/` |

The Sentinel-2 and AlphaEarth tiles (about 2.4 GB) are not included; they can be exported again with the scripts
in `gee/`.

## Reproducing the results

1. Export the tiles with `gee/gee_export_foundation_model_inputs_v2.js` and
   `gee/gee_export_alphaearth_inputs_v2.js`.
2. Run `notebooks/v5_final_runs/kaggle_fixes_v5_all.ipynb` on Kaggle (GPU). It trains and scores all models and
   writes the files in `results/v5/raw/`.
3. Build the result tables: `python results/build_data_current.py`, then `python results/make_tables.py`.
4. Run the analyses in `analysis/` (each script lists its arguments at the top).
5. Draw a figure: `cd figures/Fig04_transfer && python make_fig04_transfer.py` (outputs go to `out/`).

The figure scripts use Times New Roman, which is not included for licence reasons. Put the `.ttf` files in
`figures/_style/fonts/`; otherwise matplotlib uses its default serif font and some layouts may shift. Figs. 1 and 3
and the map preparation scripts also need `rasterio` and `pyproj` (see `requirements.txt`).

## Data sources

- Annual Crop Inventory 2020 and field-survey data: Agriculture and Agri-Food Canada.
- Sentinel-2 Level-2A surface reflectance: Copernicus programme, European Space Agency, via Google Earth Engine.
- AlphaEarth Foundations Satellite Embedding (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL): Google and Google DeepMind,
  via Google Earth Engine.

## Licence

Code: MIT (`LICENSE`). Results and data files: CC BY 4.0 (`LICENSE-DATA.md`).
