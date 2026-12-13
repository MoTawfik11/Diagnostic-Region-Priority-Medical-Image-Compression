# Final measured results

These are real runs of the lightweight prototype, not clinical validation or a reproduction of the full catalog paper. One seed, one model size and one 100-epoch training budget were used. These are the final measurements for this submission within that fixed experimental scope.

Dataset: 700 slices / 140 subjects. Patient splits extend the previous sample without moving existing subjects; pilot assignments are also preserved. Split: 490/105/105 slices, 98/21/21 subjects. Input: 512×512 grayscale, HU [-1000, 400], 8-bit display images.

Rate includes the entire encoded image file, including allocation map and headers; shared model weights are excluded and reported separately. Metrics are equal-weight averages over subjects. JPEG2000 is matched image by image to each learned stream's measured rate.

Training epoch-loop time (including validation, excluding initialization, data loading and checkpoint writes): uniform: 346.6 s across 100 epochs; roi_loss: 353.2 s across 100 epochs; roi_gain: 440.8 s across 100 epochs.

![Training curves](training_curves.png)

## Validation

The table below reports **base gain 1**, specified before test evaluation. Other measured points are in the CSVs and RD plot; this is not a selection of the best operating point.

| Variant | Measured bpp | ROI PSNR | Background PSNR | Global PSNR | Matched JPEG2000 ROI PSNR | ROI difference vs JPEG2000 (95% subject bootstrap CI) |
|---|---:|---:|---:|---:|---:|---|
| uniform | 0.1357 | 24.67 | 31.21 | 31.21 | 26.12 | -1.45 dB [-2.15, -0.69] |
| roi_loss | 0.1509 | 25.01 | 30.70 | 30.70 | 26.75 | -1.72 dB [-2.62, -0.77] |
| roi_gain | 0.1369 | 26.21 | 30.36 | 30.36 | 26.22 | -0.00 dB [-0.92, +0.93] |

The confidence intervals include only image pairs within the 2% rate-matching tolerance. The summary CSV additionally reports match-failure counts. JPEG2000 rates differ slightly from each learned rate; inspect achieved values.

![Regional rate–distortion curves](val/all_rate_distortion.png)

Full data: [summary](val/summary.csv), [paired differences and intervals](val/paired_vs_jpeg2000.csv).

### ROI-priority codec across all four rates

| Base gain | Learned bpp | Matched JPEG2000 bpp | Learned ROI PSNR | JPEG2000 ROI PSNR | ROI difference (95% CI) | Background difference |
|---:|---:|---:|---:|---:|---|---:|
| 0.5 | 0.0822 | 0.0822 | 25.69 | 22.55 | +3.18 [+2.21, +4.26] | -0.53 |
| 1 | 0.1369 | 0.1369 | 26.21 | 26.22 | -0.00 [-0.92, +0.93] | -1.27 |
| 2 | 0.2288 | 0.2290 | 26.40 | 29.59 | -3.19 [-4.05, -2.27] | -3.14 |
| 4 | 0.3688 | 0.3681 | 26.46 | 33.27 | -6.81 [-7.89, -5.76] | -5.50 |

A positive ROI difference is an advantage at that operating point only; negative background differences expose the cost outside the ROI. Quality differences are in dB. The full curve, including worse points, is reported.

### Allocation ablation

At **0.2631 bpp**, interpolated inside the overlapping measured average-bpp interval:

| Variant | ROI PSNR | Background PSNR | Global PSNR |
|---|---:|---:|---:|
| uniform | 25.64 | 31.97 | 31.96 |
| roi_loss | 25.84 | 31.33 | 31.32 |
| roi_gain | 26.42 | 31.30 | 31.30 |

These ablation values are **interpolated**, not additional encoded operating points. E1→E2 changes ROI loss weighting; E2→E3 adds spatial gains with the same ROI loss weight. Same data, architecture, seed and epoch budget were used. Check the curves before drawing a causal conclusion from a single point.

[All interpolation points](val/ablation_interpolated.csv).

![First manifest case at gain 1](val/comparison_gain_1.png)

Qualitative case selection: first image in that split's manifest order, not the best result. Green contours show the evaluation mask. Identical ROI views and display range are used.

## Held-out test

The table below reports **base gain 1**, specified before test evaluation. Other measured points are in the CSVs and RD plot; this is not a selection of the best operating point.

| Variant | Measured bpp | ROI PSNR | Background PSNR | Global PSNR | Matched JPEG2000 ROI PSNR | ROI difference vs JPEG2000 (95% subject bootstrap CI) |
|---|---:|---:|---:|---:|---:|---|
| uniform | 0.1360 | 24.47 | 30.80 | 30.78 | 26.31 | -1.76 dB [-2.41, -1.07] |
| roi_loss | 0.1514 | 24.84 | 30.31 | 30.30 | 26.77 | -1.93 dB [-2.56, -1.26] |
| roi_gain | 0.1376 | 26.29 | 30.01 | 30.00 | 26.34 | -0.04 dB [-0.89, +0.87] |

The confidence intervals include only image pairs within the 2% rate-matching tolerance. The summary CSV additionally reports match-failure counts. JPEG2000 rates differ slightly from each learned rate; inspect achieved values.

![Regional rate–distortion curves](test/all_rate_distortion.png)

Full data: [summary](test/summary.csv), [paired differences and intervals](test/paired_vs_jpeg2000.csv).

### ROI-priority codec across all four rates

| Base gain | Learned bpp | Matched JPEG2000 bpp | Learned ROI PSNR | JPEG2000 ROI PSNR | ROI difference (95% CI) | Background difference |
|---:|---:|---:|---:|---:|---|---:|
| 0.5 | 0.0828 | 0.0828 | 25.57 | 23.00 | +2.57 [+1.60, +3.75] | -0.26 |
| 1 | 0.1376 | 0.1378 | 26.29 | 26.34 | -0.04 [-0.89, +0.87] | -0.92 |
| 2 | 0.2298 | 0.2302 | 26.43 | 29.35 | -2.92 [-3.89, -1.91] | -2.56 |
| 4 | 0.3699 | 0.3700 | 26.46 | 32.34 | -5.89 [-7.00, -4.73] | -4.81 |

A positive ROI difference is an advantage at that operating point only; negative background differences expose the cost outside the ROI. Quality differences are in dB. The full curve, including worse points, is reported.

### Allocation ablation

At **0.2635 bpp**, interpolated inside the overlapping measured average-bpp interval:

| Variant | ROI PSNR | Background PSNR | Global PSNR |
|---|---:|---:|---:|
| uniform | 25.64 | 31.47 | 31.46 |
| roi_loss | 25.75 | 30.88 | 30.87 |
| roi_gain | 26.44 | 30.86 | 30.85 |

These ablation values are **interpolated**, not additional encoded operating points. E1→E2 changes ROI loss weighting; E2→E3 adds spatial gains with the same ROI loss weight. Same data, architecture, seed and epoch budget were used. Check the curves before drawing a causal conclusion from a single point.

[All interpolation points](test/ablation_interpolated.csv).

![First manifest case at gain 1](test/comparison_gain_1.png)

Qualitative case selection: first image in that split's manifest order, not the best result. Green contours show the evaluation mask. Identical ROI views and display range are used.

## Interpretation and scope

Read the measured signs of the quality differences: negative means the learned codec is worse than its matched JPEG2000 baseline. A trained codec is not automatically better than JPEG2000. ROI prioritization can help relative to a uniform learned model while still losing to the external codec.

The ablation, background degradation and full RD curves determine whether the allocation design has a useful effect. Avoid claiming an improvement from the gain setting alone. Additional seeds, more subjects, longer training and a stronger entropy model would be further experiments, not findings from these runs.

The completed [final report](../../reports/m3_final.pdf) contains the literature review, confirmed two-author contributions, methodology and interpretation. Both authors confirmed their review of the work. See [project instructions](../../README.md) for the separate presentation, repository-access and course-policy items.

Additional held-out case and ROI-size analysis: [worst, median and best cases](test/FAILURE_ANALYSIS.md), [per-case differences](test/case_analysis.csv), [ROI-area strata](test/roi_size_analysis.csv). These show both successful and unsuccessful cases with shared-scale error maps.

Dataset attribution: Armato III et al. (2015), *Data From LIDC-IDRI*, The Cancer Imaging Archive, DOI [10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Images shown here were converted to windowed 8-bit images, masked and compressed. Full required citation and acknowledgement: [official text export](../../docs/DATASET_CITATION.txt). Follow [TCIA usage terms](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/).
