# Diagnostic-Region-Priority Medical Image Compression

CSE 681 project 10, by **Mohamed Tawfik Elkholy (2600304)** and **Tasneem Galal Habbk (2600290)**. The instructor approved this two-member team.

The codec uses supplied nodule masks to prioritize CT image regions during learned compression. The final dataset contains **700 slices from 140 patients**: 490/105/105 slices and 98/21/21 patients in training/validation/test. At the lowest tested gain, test ROI PSNR improves by 2.57 dB near 0.083 bpp compared with rate-matched JPEG2000, with a background difference of -0.26 dB. JPEG2000 performs better at higher rates. These are image-reconstruction measurements, without clinical validation.

## Setup

Run from this directory using Python 3.10:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install "setuptools>=68" wheel
.venv/Scripts/python.exe -m pip install --no-deps --no-build-isolation -e .
```

Install a PyTorch build suitable for your CPU/GPU. The recorded experiment used PyTorch 2.5.1+cu121. Commands default to CPU; select `--device cuda` explicitly when appropriate. Reinstall this package editable after copying the project to a new location. The demo and experiment runner also explicitly point their subprocesses at this directory's source.

## Run the demo

```powershell
.venv/Scripts/python.exe scripts/demo.py
```

This encodes and decodes in separate CPU processes, matches JPEG2000 by file size and saves `outputs/demo/comparison.png` and `outputs/demo/metrics.json`. Repeating the demo replaces its disposable output files. The decoder receives only the compressed file and matching shared checkpoint.

To decode the saved sample without restoring any input medical images:

```powershell
.venv/Scripts/python.exe -m roi_codec.cli decode --checkpoint outputs/dataset_700/training/roi_gain/best.pt --input outputs/dataset_700/demo/image.roic --output outputs/demo/reconstruction.png
```

## Dataset and attribution

Data come from [TCIA LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/), DOI [10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX). The recorded collection license is [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/legalcode.en); follow the [TCIA usage policies](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/) and [disclaimer](https://www.cancerimagingarchive.net/disclaimer/). The exact official citation and required acknowledgement are in [DATASET_CITATION.txt](docs/DATASET_CITATION.txt).

Images are derived 512×512, 8-bit grayscale windows from [-1000,400] HU. Masks combine radiologists' polygon annotations after applying within-reader/nodule exclusions. They are not consensus masks or malignancy labels. No attempt at re-identification is permitted or undertaken.

`data/manifests/lidc_700.json` fixes the selected instances, patient splits and source/image/mask hashes. Parent/pilot manifests and selection records retain the sampling lineage. Do not resample patients to restore missing files:

```powershell
.venv/Scripts/python.exe scripts/probe_data_access.py
.venv/Scripts/python.exe scripts/reproduce_data.py
```

These commands need network access when official annotations or DICOM instances are missing. Local data already matching the manifest is reused. The historical frozen protocol is preserved unchanged in [DATASET_700.md](docs/DATASET_700.md); its old acquisition commands describe the original experiment, while the commands in this README apply to the cleaned project.

## Training and evaluation

Saved results and selected `best.pt` checkpoints remain in `outputs/dataset_700/` and `results/dataset_700/`. Use new directories for a reproduction run; default safeguards prevent replacing recorded measurements.

```powershell
.venv/Scripts/python.exe scripts/run_experiments.py --stage train --output-root outputs/reproduction --device cuda
.venv/Scripts/python.exe scripts/run_experiments.py --stage val --output-root outputs/reproduction --device cpu
.venv/Scripts/python.exe scripts/analyze_results.py --runs-root outputs/reproduction --output results/reproduction --split val
.venv/Scripts/python.exe scripts/freeze_protocol.py --runs-root outputs/reproduction --output results/reproduction/protocol_freeze.json
.venv/Scripts/python.exe scripts/run_experiments.py --stage test --output-root outputs/reproduction --device cpu
.venv/Scripts/python.exe scripts/analyze_results.py --runs-root outputs/reproduction --output results/reproduction --split test
.venv/Scripts/python.exe scripts/failure_analysis.py --runs-root outputs/reproduction --output results/reproduction --split test
```

Optional allocation-ratio ablation: `scripts/run_experiments.py --stage ablation --output-root outputs/reproduction --device cpu`. Help for individual codec operations: `python -m roi_codec.cli --help`. CPU training is available by selecting `--device cpu`; it changes runtime.

## Project structure

| Path | Purpose |
|---|---|
| `src/roi_codec/` | Codec, entropy coding, metrics, training, dataset restoration and statistical analysis |
| `scripts/` | Seven commands for demo, restoration, experiments, analysis and freezing |
| `configs/experiments_700.json` | Final model/training settings and three variants |
| `data/manifests/` | Frozen dataset and selection lineage |
| `docs/` | Exact required dataset attribution and immutable original protocol |
| `outputs/dataset_700/` | Selected models, histories, compressed files and run metadata |
| `results/dataset_700/` | Recorded summaries, uncertainty intervals, plots and failure analysis |
| `reports/` | Final LaTeX/PDF and its two figure assets |
| `tests/` | Tests for the retained codec and workflow |

The five one-time setup/packaging/sampling scripts and the obsolete expansion test were removed from this submitted copy. Unused `last.pt` files were removed; the validation-selected `best.pt` models are retained. Cleanup backups are stored outside this directory under the workspace `_archive/submitted_cleanup_2026-12-12/`. The existing `.venv` remains local and should be excluded when sharing the project.
