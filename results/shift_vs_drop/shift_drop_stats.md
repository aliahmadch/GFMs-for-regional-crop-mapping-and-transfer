| Scope | Accuracy drop | Shift measure | Spearman rho (95% CI) | Permutation p | n |
|---|---|---|---|---|---|
| ON + NB | recall drop | class-structure loss | 0.83 (0.59 to 0.92) | 0.000 | 20 |
| ON + NB | recall drop | centroid offset | 0.32 (-0.28 to 0.74) | 0.172 | 20 |
| ON + NB | f1 drop | class-structure loss | 0.78 (0.53 to 0.91) | 0.000 | 20 |
| ON + NB | f1 drop | centroid offset | 0.24 (-0.34 to 0.66) | 0.311 | 20 |
| ON | recall drop | class-structure loss | 0.71 (0.05 to 0.96) | 0.026 | 10 |
| ON | recall drop | centroid offset | 0.04 (-0.95 to 0.77) | 0.924 | 10 |
| ON | f1 drop | class-structure loss | 0.66 (0.07 to 0.92) | 0.042 | 10 |
| ON | f1 drop | centroid offset | -0.20 (-0.87 to 0.55) | 0.588 | 10 |
| NB | recall drop | class-structure loss | 0.94 (0.66 to 1.00) | 0.000 | 10 |
| NB | recall drop | centroid offset | 0.77 (0.15 to 0.99) | 0.013 | 10 |
| NB | f1 drop | class-structure loss | 0.89 (0.54 to 0.99) | 0.001 | 10 |
| NB | f1 drop | centroid offset | 0.84 (0.36 to 1.00) | 0.003 | 10 |

Per model (10 class-region pairs each), Spearman rho of recall drop with: class-structure loss / centroid offset

- AlphaEarth + RF (AlphaEarth): 0.85 / 0.07
- AlphaEarth + U-Net head (AlphaEarth): 0.92 / 0.03
- AlphaEarth + XGBoost (AlphaEarth): 0.85 / 0.03
- Prithvi (fine-tuned) (Sentinel-2): 0.52 / 0.45
- Prithvi (frozen) (Sentinel-2): 0.65 / 0.45
- S2 + RF (Sentinel-2): 0.75 / 0.62
- S2 + XGBoost (Sentinel-2): 0.67 / 0.55
- SegFormer-B0 (Sentinel-2): 0.71 / 0.68
- TerraMind (frozen) (Sentinel-2): 0.66 / 0.28
- U-Net (Sentinel-2): 0.82 / 0.58
- U-Net control (1 step) (Sentinel-2): 0.60 / 0.07
- U-Net control (4 steps) (Sentinel-2): 0.87 / 0.56

Units (space-mean over models)

| space | target | cls | offset | nc_recall_pei | nc_recall | structure_loss | recall_pei | recall_target | recall_drop | f1_drop | support_target | n_models |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AlphaEarth | NB | Barley | 0.749 | 0.668 | 0.250 | 0.418 | 0.750 | 0.386 | 0.364 | 0.652 | 1263.000 | 3 |
| AlphaEarth | NB | Corn for Grain | 0.564 | 0.805 | 0.860 | -0.055 | 0.800 | 0.838 | -0.038 | -0.094 | 23844.000 | 3 |
| AlphaEarth | NB | Pasture and Forages | 0.566 | 0.894 | 0.965 | -0.071 | 0.889 | 0.974 | -0.085 | -0.064 | 498744.000 | 3 |
| AlphaEarth | NB | Potatoes | 1.051 | 0.898 | 0.118 | 0.780 | 0.882 | 0.129 | 0.752 | 0.793 | 914.000 | 3 |
| AlphaEarth | NB | Wheat | 0.723 | 0.633 | 0.196 | 0.437 | 0.748 | 0.085 | 0.664 | 0.604 | 639.000 | 3 |
| AlphaEarth | ON | Barley | 1.445 | 0.668 | 0.358 | 0.310 | 0.750 | 0.358 | 0.392 | 0.454 | 137360.000 | 3 |
| AlphaEarth | ON | Corn for Grain | 1.591 | 0.805 | 0.836 | -0.031 | 0.800 | 0.683 | 0.118 | -0.017 | 681933.000 | 3 |
| AlphaEarth | ON | Pasture and Forages | 1.620 | 0.894 | 0.754 | 0.140 | 0.889 | 0.841 | 0.047 | 0.063 | 1671440.000 | 3 |
| AlphaEarth | ON | Potatoes | 1.559 | 0.898 | 0.501 | 0.397 | 0.882 | 0.801 | 0.081 | 0.307 | 91807.000 | 3 |
| AlphaEarth | ON | Wheat | 1.776 | 0.633 | 0.747 | -0.113 | 0.748 | 0.728 | 0.020 | -0.029 | 461055.000 | 3 |
| Sentinel-2 | NB | Barley | 0.638 | 0.399 | 0.256 | 0.142 | 0.665 | 0.277 | 0.389 | 0.588 | 1263.000 | 9 |
| Sentinel-2 | NB | Corn for Grain | 0.723 | 0.588 | 0.493 | 0.095 | 0.615 | 0.575 | 0.040 | -0.031 | 23844.000 | 9 |
| Sentinel-2 | NB | Pasture and Forages | 0.302 | 0.786 | 0.843 | -0.058 | 0.857 | 0.953 | -0.096 | -0.092 | 498744.000 | 9 |
| Sentinel-2 | NB | Potatoes | 0.832 | 0.622 | 0.221 | 0.402 | 0.826 | 0.214 | 0.611 | 0.766 | 914.000 | 9 |
| Sentinel-2 | NB | Wheat | 0.900 | 0.579 | 0.500 | 0.079 | 0.541 | 0.212 | 0.329 | 0.419 | 639.000 | 9 |
| Sentinel-2 | ON | Barley | 0.810 | 0.399 | 0.197 | 0.202 | 0.665 | 0.245 | 0.421 | 0.421 | 137360.000 | 9 |
| Sentinel-2 | ON | Corn for Grain | 0.781 | 0.588 | 0.658 | -0.071 | 0.615 | 0.616 | -0.001 | -0.081 | 681933.000 | 9 |
| Sentinel-2 | ON | Pasture and Forages | 0.681 | 0.786 | 0.922 | -0.137 | 0.857 | 0.888 | -0.031 | 0.072 | 1671440.000 | 9 |
| Sentinel-2 | ON | Potatoes | 0.895 | 0.622 | 0.302 | 0.320 | 0.826 | 0.590 | 0.235 | 0.431 | 91807.000 | 9 |
| Sentinel-2 | ON | Wheat | 1.319 | 0.579 | 0.122 | 0.457 | 0.541 | 0.203 | 0.338 | 0.195 | 461055.000 | 9 |
