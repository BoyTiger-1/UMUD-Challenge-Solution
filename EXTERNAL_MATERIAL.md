# External material used

Everything used besides the UMUD challenge data. We did not annotate or correct any test image.
The blend itself uses only the six component output files.

| Used by | Material | What it is | Access (Nov 2026) | Licence |
|---|---|---|---|---|
| G | Kaggle dataset [`shivateja005/umud-solution-code-and-measurements`](https://www.kaggle.com/datasets/shivateja005/umud-solution-code-and-measurements) | G's full repository (`src/umud`, configs, scripts, trainers under `kaggle/`) and its per-image raw measurement tables produced by its own networks | Public | GPL-3.0-only (+ Apache-2.0 third-party parts) |
| W | Kaggle dataset [`watehell/umud-r34-unet-weights`](https://www.kaggle.com/datasets/watehell/umud-r34-unet-weights) | Two ResNet-34 U-Net checkpoints plus their training scripts (`train_seg.py`, `prep.py`), trained only on the challenge masks from an ImageNet-pretrained encoder | Public | not stated |
| W | `segmentation-models-pytorch`, `rapidocr-onnxruntime` (pip) | Libraries | Public | MIT / Apache-2.0 |
| W, H, G | ImageNet-pretrained encoder weights (via `segmentation-models-pytorch` / timm) | Standard pretrained backbones | Public | per model card |
| H | Kaggle datasets `honghanhhh/umud-weights-smp`, `honghanhhh/umud-weights-plain` and a reference CSV `baseline_0374.csv` | Trained U-Nets | **No longer public** | not stated |
| H | (replacement) H's own `mode="full"` path | Retrains both U-Nets from the challenge masks; we ran it ourselves, see README | Code in `source_notebooks/` | Apache-2.0 |
| S | Kaggle dataset `umud-barrier-0400-models` (mounted at `/kaggle/input/umud-barrier-0400-models`) | 10-fold UNet4 checkpoints, anchor predictions `vera_raw.csv`, inference cache `raw_ens_midpoint.npz`; S contains inference code only | **Not public** | not stated |
| S (public route) | Kaggle dataset [`akshaysharma2136/umud-5fold-unet4-sota-models`](https://www.kaggle.com/datasets/akshaysharma2136/umud-5fold-unet4-sota-models) | Ten UNet4 checkpoints (5 aponeurosis, 5 fascicle) loaded by S in place of the non-public dataset | Public | CC0-1.0 |
| S (public route) | Notebook [`dreaddevelopment/vera-seg-centerline-mt-correction-lb-0-45134`](https://www.kaggle.com/code/dreaddevelopment/vera-seg-centerline-mt-correction-lb-0-45134) | Its published 309-row prediction table, used as S's anchor `vera_raw.csv` (copy in `s_public_rebuild/`) | Public | Apache-2.0 (Kaggle default) |
| E, N | none | No external datasets | – | – |
