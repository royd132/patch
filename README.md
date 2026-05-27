# BBO-GTR+CorrPatchNet

This repository contains the experimental code for the BBO-optimized GTR+CorrPatchNet time-series forecasting model.

## Main Files

- `主模型-优化算法+MKAN+改进的patchtst模型/模型/models/PatchTST_GTRPlus.py`: final GTR+CorrPatchNet model. The GTR+ block uses the original residual form `x + Dropout(h)`.
- `主模型-优化算法+MKAN+改进的patchtst模型/模型/models/PatchTST.py`: CorrPatchNet/PatchTST backbone and prediction head.
- `主模型-优化算法+MKAN+改进的patchtst模型/模型/layers/Transformer_EncDec.py`: MVCA/CoherenceAttention encoder implementation.
- `主模型-优化算法+MKAN+改进的patchtst模型/模型/BBO_GTRPlus_CorrPatchNet.py`: local BBO training script.
- `主模型-优化算法+MKAN+改进的patchtst模型/模型/pv_strict_official_benchmark.py`: public PV benchmark with official external baselines.
- `主模型-优化算法+MKAN+改进的patchtst模型/模型/pv_ablation_benchmark.py`: ablation experiments.
- `主模型-优化算法+MKAN+改进的patchtst模型/模型/pv_prediction_plots.py`: prediction curve visualization.

## Notes

Downloaded public datasets, copied official baseline repositories, local data files, IDE settings, Python caches, and model checkpoints are excluded from Git.
