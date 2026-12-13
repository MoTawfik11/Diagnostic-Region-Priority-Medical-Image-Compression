# Descriptive failure and ROI-size analysis

All cases and four gain settings are retained in case_analysis.csv. Area bins are fixed at <64, 64–255 and ≥256 pixels. ROI-size tables are descriptive image-level summaries, not independent patient confidence intervals.

The figures below use the pre-specified lowest gain (0.5), select only pairs within the 2% rate tolerance, and display the worst, median and best ROI-PSNR differences. This exposes both failures and successes; it is not best-case-only reporting.

Worst case: LIDC-IDRI-0863_176913841742491770679805093718; ROI difference -4.67 dB; background difference +0.30 dB; ROI area 22 pixels.

![worst case](low_rate_worst_case.png)

Median case: LIDC-IDRI-0228_215173048221820585101368215459; ROI difference +1.80 dB; background difference -0.68 dB; ROI area 160 pixels.

![median case](low_rate_median_case.png)

Best case: LIDC-IDRI-0955_431284971545447998611013555373; ROI difference +19.91 dB; background difference -0.06 dB; ROI area 12 pixels.

![best case](low_rate_best_case.png)

Nodule masks and pixel metrics do not establish clinical fidelity or diagnostic correctness. Possible mechanisms to investigate include small-ROI downsampling, transform capacity, coarse-map dilation and quantization; the plots alone do not prove which mechanism caused an individual result.
