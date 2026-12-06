# UMUD Challenge: final submission (ensemble of public pipelines)

Reproduction package for the final submission of team **Ronit Agarwal** to the
[UMUD Challenge: Muscle Architecture in Ultrasound Data](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data)
(Kaggle, 2026).

| | |
|---|---|
| Submission file | `U41_S55_U36.csv` |
| Private leaderboard | **0.22681** (UMUD score, lower is better) |
| Public leaderboard | 0.19408 |
| SHA-256 of submitted file | `807553715bce23a14c44801f858b10a4da09a4035080176727f6bfcd19919309` |

## Method

The submission does **not** contain a new model. It is an output-level, per-target
weighted ensemble of six public Kaggle notebooks, each of which predicts
`pa_deg`, `fl_mm` and `mt_mm` for the 309 test images from the challenge data.
All credit for the underlying pipelines belongs to their authors (table below).

```
U19 = 0.55·H + 0.05·mean(E, N) + 0.40·S
U36 = per-target blend of U19 with W:  pa_deg 70/30,  fl_mm 65/35,  mt_mm 0/100 (W only)
U41 = 0.55·G + 0.45·U36                                    <- submitted
```

The blend weights are global, per-target weights chosen by hand.

### Components

| Key | Notebook (Kaggle) | Author | Version | Output SHA-256 (prefix) |
|---|---|---|---|---|
| G | [UMUD geometry-first solution LB 0.215](https://www.kaggle.com/code/shivateja005/umud-geometry-first-solution-lb-0-215) | Gaddam ShivaTeja (`shivateja005`) | v5 | `087162624c7c` |
| H | [UMUD Pipeline v2, LB 0.3389](https://www.kaggle.com/code/honghanhhh/umud-pipeline-v2-lb-0-3389) | Hanh Tran (`honghanhhh`) | v1 | `0760d727409c` |
| E | [[LB 0.374] Geometry Over Masks pipeline](https://www.kaggle.com/code/easonyanyan/lb-0-374-geometry-over-masks-pipeline) | `easonyanyan` | v2 | `d7652cdd0ea2` |
| N | [Multi-Scale Geometric Engine 0.37450](https://www.kaggle.com/code/nilanjansaha123/multi-scale-geometric-engine-0-37450) | Nilanjan Saha (`nilanjansaha123`) | v1 | `26fa5cf91663` |
| S | [AnatomyNet: Biomechanical U-Net](https://www.kaggle.com/code/soukeaizenz/anatomynet-biomechanical-u-net-0-399-1-sota) | `soukeaizenz` | v5 | `e04b15d22ec3` |
| W | [physical scale + U-Net geometry](https://www.kaggle.com/code/watehell/ans-is-simple-physical-scale-u-net-geometry) | `watehell` | v1 | `36828530841d` |

Full hashes are in `blend.py`. Snapshots of the six notebooks, as used, are in
`source_notebooks/` (public Kaggle notebooks are released under Apache-2.0; see `NOTICE`).

External material used by the components (all on Kaggle):

* G: dataset [`shivateja005/umud-solution-code-and-measurements`](https://www.kaggle.com/datasets/shivateja005/umud-solution-code-and-measurements)
* W: dataset [`watehell/umud-r34-unet-weights`](https://www.kaggle.com/datasets/watehell/umud-r34-unet-weights)
* H: U-Net weights `honghanhhh/umud-weights-smp`, `honghanhhh/umud-weights-plain` and a reference CSV
  `baseline_0374.csv`. The notebook can also **retrain both U-Nets from the challenge training masks**
  (`mode="full"`, about 1.5 h on a T4); see "Level 2" below.
* S: files from the Kaggle dataset `umud-barrier-0400-models` (10-fold UNet4 checkpoints, the anchor
  predictions `vera_raw.csv` and the inference cache `raw_ens_midpoint.npz`). The dataset is not public.
  S can also be run entirely from public material (see "S from public material" below): the public
  UNet4 checkpoints [`akshaysharma2136/umud-5fold-unet4-sota-models`](https://www.kaggle.com/datasets/akshaysharma2136/umud-5fold-unet4-sota-models)
  (CC0) and the prediction table published in the public notebook
  [Vera - Seg-Centerline MT Correction](https://www.kaggle.com/code/dreaddevelopment/vera-seg-centerline-mt-correction-lb-0-45134)
  as `vera_raw.csv`.
* E, N: no external datasets.

The full list, with access status and licences, is in `EXTERNAL_MATERIAL.md`; software versions are in
`ENVIRONMENT.md`.

## Reproducing

### Environment

Python 3.12, `pandas==3.0.6`, `numpy==2.5.4` (`pip install -r requirements.txt`).
The blend is CPU-only and runs in under a second. The component notebooks run on
Kaggle's standard Python image (see each notebook; S, W and H use a GPU).

### Level 1: blend from the component outputs (exact)

1. Download each component's `submission.csv` (Kaggle notebook → *Output*), or attach
   all six notebooks as inputs to a Kaggle notebook, and save them as
   `components/{G_shivateja005,H_honghanhhh,E_easonyanyan,N_nilanjansaha123,S_soukeaizenz,W_watehell}.csv`.
2. Run

   ```bash
   pip install -r requirements.txt
   python blend.py components submission.csv
   ```

   `blend.py` checks the SHA-256 of every input and then writes `submission.csv`. The result equals the
   submitted file to within floating-point rounding (max abs. difference 4e-14).

The notebook `reproduce_umud_blend.ipynb` does the same on Kaggle with the six notebooks
attached as inputs, with no manual download.

### Level 2: full inference from the challenge data

Re-run each component notebook on Kaggle with the challenge data attached (Run All), take its
`submission.csv`, then run Level 1. Notebooks that train neural networks (S, W, and H in `full` mode)
are not bit-reproducible across GPU runs, so the regenerated outputs and therefore the
final score may differ slightly from the submitted values. Use `python blend.py --no-verify`
to blend regenerated outputs whose hashes differ.

**Re-run results (November 2026).** We re-ran the components as private copies on Kaggle:

| Component | Re-run result |
|---|---|
| G, W, E, N | Byte-identical to the files used (SHA-256 match) |
| H, retrained from the challenge data (`mode="full"`) | `pa_deg` and `fl_mm` identical; `mt_mm` differs slightly (r = 0.956) because the U-Nets were retrained |
| S, from public material only (see below) | r = 0.996 / 0.9997 / 0.996 (pa / fl / mt) against the file used |

U41 does not use H's `mt_mm` (that column is 100% W after step 2). So the blend of the
re-run outputs plus the original S file reproduces the submitted file exactly (private
LB 0.22681).

### S from public material

`s_public_rebuild/anatomynet_public_weights.ipynb` is the S notebook (v5) with one added setup cell and
live inference switched on (`RUN_FULL_INFERENCE = True`), so it needs no inference cache. The setup cell

* copies the ten public UNet4 checkpoints of
  [`akshaysharma2136/umud-5fold-unet4-sota-models`](https://www.kaggle.com/datasets/akshaysharma2136/umud-5fold-unet4-sota-models)
  (CC0; `apo_fold{0-4}_best.pt`, `fasc_fold{0-4}_best.pt`) to the file names S looks for, and
* writes `vera_raw.csv` from the 309-row prediction table published in the public notebook
  [Vera - Seg-Centerline MT Correction (LB 0.45134)](https://www.kaggle.com/code/dreaddevelopment/vera-seg-centerline-mt-correction-lb-0-45134)
  by `dreaddevelopment` (also saved here as `s_public_rebuild/vera_raw.csv`).

Run it on Kaggle with the challenge data and that dataset attached (GPU about 15 min; CPU about 4 h).
Its output (`s_public_rebuild/S_public_rebuild.csv`) was identical on GPU and CPU. Blending it in place of
the original S file:

```bash
cp -r components components_public_S
cp s_public_rebuild/S_public_rebuild.csv components_public_S/S_soukeaizenz.csv
python blend.py --no-verify components_public_S submission.csv
```

gives `s_public_rebuild/U41_publicS.csv`, which differs from the submitted file by at most 0.13 deg
(`pa_deg`) and 0.20 mm (`fl_mm`), with `mt_mm` identical. Scored as a late submission (December 2026):

| | Public LB | Private LB |
|---|---|---|
| Submitted file (original S) | 0.19408 | 0.22681 |
| Blend with S from public material | 0.19405 | 0.22635 |

## Licence

Code in this repository: GPL-3.0-only (`LICENSE`), as required of winners by the challenge rules.
Component notebooks: © their authors, under the licences listed in `NOTICE` (G: GPL-3.0-only; the others
Apache-2.0, text in `LICENSES/Apache-2.0.txt`). Challenge data are not redistributed here.

## Contact

Ronit Agarwal (Kaggle: `ronitagarwal1`).

## Citation

See `CITATION.cff`.
