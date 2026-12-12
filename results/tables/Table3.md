| Tier | Model | PEI test | NB windows | ON windows | Drop, PEI to ON |
|---|---|---|---|---|---|
| Classical | Random Forest (S2) | 0.722 ± 0.002 | 0.829 ± 0.000 | 0.547 ± 0.004 | 0.175 |
| Classical | XGBoost (S2) | 0.724 ± 0.002 | 0.825 ± 0.005 | 0.551 ± 0.005 | 0.173 |
| Conventional | U-Net (ResNet34) | 0.765 ± 0.006 | 0.842 ± 0.043 | 0.520 ± 0.029 | 0.244 |
| Conventional | SegFormer-B0 | 0.761 ± 0.005 | 0.865 ± 0.010 | 0.504 ± 0.022 | 0.257 |
| Foundation | Prithvi-EO-2.0, frozen | 0.643 ± 0.002 | 0.739 ± 0.004 | 0.459 ± 0.008 | 0.184 |
| Foundation | Prithvi-EO-2.0, fine-tuned | 0.691 ± 0.002 | 0.773 ± 0.003 | 0.491 ± 0.005 | 0.200 |
| Foundation | TerraMind-v1-B, frozen | 0.543 ± 0.003 | 0.730 ± 0.021 | 0.363 ± 0.020 | 0.180 |
| Foundation | AlphaEarth + RF | 0.786 ± 0.001 | **0.913 ± 0.000** | 0.617 ± 0.006 | 0.169 |
| Foundation | AlphaEarth + XGBoost | 0.782 ± 0.002 | 0.906 ± 0.003 | **0.647 ± 0.015** | 0.135 |
| Foundation | AlphaEarth + U-Net head | **0.794 ± 0.003** | 0.905 ± 0.004 | 0.632 ± 0.023 | 0.162 |
| Control | U-Net, 24 channelsᵃ | 0.764 ± 0.004 | 0.836 ± 0.053 | 0.516 ± 0.020 | 0.249 |
| Control | U-Net, 1 dateᵇ | 0.605 ± 0.012 | 0.824 ± 0.015 | 0.401 ± 0.005 | 0.204 |
