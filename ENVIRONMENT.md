# Computational environment

## Blend (this package)

| | |
|---|---|
| Python | 3.12.15 |
| pandas | 3.0.6 |
| numpy | 2.5.4 |
| Hardware | CPU only, under 1 second, under 100 MB RAM |
| OS used | macOS 26 (Darwin 25.6); also runs on the Kaggle Python image |

```bash
pip install -r requirements.txt
python blend.py components submission.csv
```

## Component notebooks

Each component was run as a Kaggle notebook on Kaggle's Python Docker image. The image digest
below is the one pinned in each notebook's metadata (`gcr.io/kaggle-images/python@sha256:...`,
or `gcr.io/kaggle-private-byod/python@sha256:...` for the two marked BYOD), and pins every
package version.

| Key | Notebook | Accelerator | Docker image digest (prefix) | Approx. run time |
|---|---|---|---|---|
| G | shivateja005/umud-geometry-first-solution-lb-0-215 (v5) | CPU (build stage); GPU for the networks in its repository | `0717e81990be591f8c5f98f0` | about 1 min (build stage) |
| H | honghanhhh/umud-pipeline-v2-lb-0-3389 (v1) | T4 GPU for `mode="full"` retraining | `17b2fc7f27c25c6c2fd42301` | about 1.5 h with retraining |
| E | easonyanyan/lb-0-374-geometry-over-masks-pipeline (v2) | CPU | `81b1e7c4b4f0f2a7e0a33943` | minutes |
| N | nilanjansaha123/multi-scale-geometric-engine-0-37450 (v1) | T4 GPU | `9a6bcfda6d03b2cd9aa347ee` (BYOD) | minutes |
| S | soukeaizenz/anatomynet-biomechanical-u-net-0-399-1-sota (v5) | T4 GPU | `37c64f7dd9c54116ecd1bcc8` | minutes (inference only) |
| W | watehell/ans-is-simple-physical-scale-u-net-geometry (v1) | T4 GPU | `9a6bcfda6d03b2cd9aa347ee` (BYOD) | minutes |

Full metadata, including the complete digests, is in `src_notebooks/<author>__<slug>/kernel-metadata.json`.
