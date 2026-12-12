| Tier | Model | PEI points, held-out east (n = 323) | PEI points, all in-region (n = 1,937) | NB points (n = 1,422) | ON points (n = 111) |
|---|---|---|---|---|---|
| Classical | Random Forest (S2) | 0.878 ± 0.007 | 0.886 ± 0.005 | 0.879 ± 0.004 | 0.807 ± 0.014 |
| Classical | XGBoost (S2) | 0.891 ± 0.018 | 0.879 ± 0.006 | 0.881 ± 0.007 | 0.821 ± 0.009 |
| Conventional | U-Net (ResNet34) | 0.834 ± 0.054 | 0.852 ± 0.022 | 0.848 ± 0.031 | 0.691 ± 0.057 |
| Conventional | SegFormer-B0 | 0.860 ± 0.015 | 0.840 ± 0.007 | 0.848 ± 0.010 | 0.664 ± 0.029 |
| Foundation | Prithvi-EO-2.0, frozen | 0.646 ± 0.014 | 0.750 ± 0.013 | 0.714 ± 0.005 | 0.600 ± 0.009 |
| Foundation | Prithvi-EO-2.0, fine-tuned | 0.690 ± 0.013 | 0.775 ± 0.001 | 0.759 ± 0.005 | 0.741 ± 0.033 |
| Foundation | TerraMind-v1-B, frozen | 0.620 ± 0.030 | 0.714 ± 0.093 | 0.746 ± 0.050 | 0.532 ± 0.043 |
| Foundation | AlphaEarth + RF | **0.908 ± 0.016** | **0.923 ± 0.002** | **0.923 ± 0.001** | **0.955 ± 0.007** |
| Foundation | AlphaEarth + XGBoost | 0.868 ± 0.002 | 0.916 ± 0.004 | 0.892 ± 0.039 | 0.945 ± 0.005 |
| Foundation | AlphaEarth + U-Net head | 0.901 ± 0.017 | 0.909 ± 0.009 | 0.908 ± 0.025 | 0.927 ± 0.014 |
| Control | U-Net, 24 channelsᵃ | 0.849 ± 0.010 | 0.855 ± 0.009 | 0.844 ± 0.044 | 0.686 ± 0.023 |
| Control | U-Net, 1 dateᵇ | 0.706 ± 0.042 | 0.752 ± 0.046 | 0.850 ± 0.026 | 0.621 ± 0.044 |
