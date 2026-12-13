# Expanded dataset and experiment

This experiment expands the original 295-image LIDC-IDRI sample to **700 valid images from 140 subjects**. All 405 additional selected images were acquired successfully. It uses the same official annotation archive, image conversion, polygon-union mask rule, codec architecture and metrics described in `METHOD.md`. The historical 295-image manifest, checkpoints and results remain separate.

The completed audit found no processed-data errors or patient overlap. Exact restoration verified source, processed-image and mask hashes for all 700 rows. The actual split is **490 training / 105 validation / 105 test images**, from 98/21/21 subjects.

## Acquisition and split protocol

- Target: 140 subjects, five annotated CT slices per subject, about 700 images.
- Retain every original image and its patient split. Verify all original file hashes first.
- Preserve eligible pilot patient assignments too, including subjects used in pilot model training.
- Select additional eligible subjects deterministically with seed 42; choose one CT series per new subject and evenly spaced positions over its annotated slices.
- Exclude the previously unavailable LIDC-IDRI-0659 before selecting new subjects, with this exclusion recorded.
- Planned quotas: 98 training, 21 validation and 21 test subjects (490/105/105 slices).
- Retain request failures and actual counts in the expanded manifest. The target is not substituted for measured counts.

## Versioned paths

| Item | Expanded version | Original version |
|---|---|---|
| Dataset manifest | `data/manifests/lidc_700.json` | `data/manifests/lidc.json` |
| Selection record | `data/manifests/lidc_700.selection.json` | `data/manifests/lidc.selection.json` |
| Experiment config | `configs/experiments_700.json` | `configs/experiments.json` |
| Checkpoints and measured files | `outputs/dataset_700/` | `outputs/` |
| Curated results | `results/dataset_700/` | `results/` |

Raw and processed assets share the existing cache. Manifest membership and hashes identify each experiment; a folder image count does not identify its sample.

## Training and measurement

Train all three variants from scratch for 100 epochs with seed 42. Architecture, loss weights, gain ratios, lambda, learning rate and four inference gains match the original configuration. Batch size is 32 in all expanded variants, using the local GPU efficiently; the original run used batch 16. Four crops are sampled per training image per epoch. Consequently, the expansion is a new experiment, not a data-size-only controlled ablation of the original run.

Select checkpoints using validation loss. Freeze the expanded config, manifest, method note, source and checkpoints before testing. Run the same actual-byte accounting and matched JPEG2000 protocol. The enlarged test split retains original test subjects, so it is not a wholly independent second benchmark; do not treat results from the two dataset versions as independent studies. No hyperparameters are selected using expanded test metrics.

Expanded comparisons run both neural transforms and JPEG2000 on CPU, with OMP/MKL thread limits set to four; training uses the GPU. Validation of a completed model can therefore overlap the remaining GPU training. Historical comparisons used GPU neural transforms. Device/timing metadata identifies each run, and runtime numbers across these dataset versions are not a controlled speed comparison. Test comparisons run after training completes.

## Commands

```powershell
.venv/Scripts/python.exe scripts/expand_dataset.py
.venv/Scripts/python.exe -m roi_codec.cli audit --manifest data/manifests/lidc_700.json --output outputs/dataset_700/data_audit
.venv/Scripts/python.exe scripts/run_experiments.py --config configs/experiments_700.json --stage train
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
.venv/Scripts/python.exe scripts/run_experiments.py --config configs/experiments_700.json --stage val --device cpu
.venv/Scripts/python.exe scripts/analyze_results.py --runs-root outputs/dataset_700 --output results/dataset_700 --split val
.venv/Scripts/python.exe scripts/freeze_protocol.py --config configs/experiments_700.json --manifest data/manifests/lidc_700.json --method docs/DATASET_700.md --runs-root outputs/dataset_700 --output results/dataset_700/protocol_freeze.json
.venv/Scripts/python.exe scripts/run_experiments.py --config configs/experiments_700.json --stage test --device cpu
.venv/Scripts/python.exe scripts/analyze_results.py --runs-root outputs/dataset_700 --output results/dataset_700 --split test
.venv/Scripts/python.exe scripts/failure_analysis.py --runs-root outputs/dataset_700 --output results/dataset_700 --manifest data/manifests/lidc_700.json --split test
.venv/Scripts/python.exe scripts/write_results_summary.py --runs-root outputs/dataset_700 --output results/dataset_700 --manifest data/manifests/lidc_700.json
.venv/Scripts/python.exe scripts/demo.py --manifest data/manifests/lidc_700.json --checkpoint outputs/dataset_700/training/roi_gain/best.pt --output outputs/dataset_700/demo
```

The downloader saves successful progress and can be rerun to retry only missing expanded records. After freezing, reproduce that exact version with `scripts/reproduce_data.py --manifest data/manifests/lidc_700.json` instead of sampling again.
