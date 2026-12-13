"""Pure patient-level aggregation, paired uncertainty and RD interpolation."""
from collections import defaultdict
import numpy as np
from .config import VARIANTS
from .io import read_csv

QUALITY_METRICS = ("roi_psnr", "background_psnr", "global_psnr", "roi_ssim", "background_ssim", "global_ssim")


def number(value):
    return float(value) if value not in ("", None) else float("nan")


def as_bool(value):
    """CSV 'False' is false, unlike Python's bool('False')."""
    if isinstance(value, str):
        if value not in ("True", "False"):
            raise ValueError(f"Invalid boolean record value: {value!r}")
        return value == "True"
    return bool(value)


def summarize_records(rows):
    """Quality uses equal patient weights; bitrate uses total bits / pixels."""
    groups = defaultdict(list)
    for row in rows:
        point = row.get("gain", row.get("target_bpp"))
        groups[row["method"], float(point)].append(row)
    summaries = []
    for (method, point), group in sorted(groups.items()):
        subjects = sorted({row["subject_id"] for row in group})
        record = dict(method=method, operating_point=point, images=len(group), subjects=len(subjects),
                      achieved_bpp=8 * sum(int(r["total_bytes"]) for r in group) / sum(int(r["pixels"]) for r in group))
        for metric in (*QUALITY_METRICS, "encode_seconds", "decode_seconds"):
            means = []
            for subject in subjects:
                values = [number(r[metric]) for r in group
                          if r["subject_id"] == subject and r.get(metric) not in ("", None)]
                if values:
                    means.append(float(np.mean(values)))
            record[metric] = float(np.mean(means)) if means else None
        # Learned rows have no matching flag; CSV serializes their missing field as blank.
        record["rate_match_failures"] = sum(not as_bool(r["rate_matched"]) for r in group
                                            if r.get("rate_matched") not in ("", None))
        summaries.append(record)
    return summaries


def paired_intervals(path, seed=42):
    rows = read_csv(path)
    result = []
    for gain in sorted({number(row["gain"]) for row in rows}):
        subset = [r for r in rows if number(r["gain"]) == gain]
        baseline = {r["id"]: r for r in subset if r["method"] == "jpeg2000"}
        methods = {r["method"] for r in subset if r["method"] != "jpeg2000"}
        if len(methods) != 1:
            raise ValueError("Each comparison file must contain one learned method and JPEG2000")
        method = methods.pop()
        learned = [r for r in subset if r["method"] == method]
        matched = [r for r in learned if as_bool(baseline[r["id"]]["rate_matched"])]
        subjects = sorted({r["subject_id"] for r in matched})
        record = dict(method=method, gain=gain, images=len(matched), subjects=len(subjects),
                      excluded_rate_mismatches=len(learned) - len(matched))
        for metric in ("roi_psnr", "background_psnr", "global_psnr"):
            deltas = np.array([np.mean([number(r[metric]) - number(baseline[r["id"]][metric])
                                       for r in matched if r["subject_id"] == subject]) for subject in subjects])
            deltas = deltas[np.isfinite(deltas)]
            if not len(deltas):
                continue
            rng = np.random.default_rng(seed)
            resamples = deltas[rng.integers(0, len(deltas), size=(10000, len(deltas)))].mean(axis=1)
            record[metric + "_delta"] = float(deltas.mean())
            record[metric + "_ci95_low"] = float(np.quantile(resamples, .025)) if len(deltas) >= 2 else None
            record[metric + "_ci95_high"] = float(np.quantile(resamples, .975)) if len(deltas) >= 2 else None
        result.append(record)
    return result


def interpolate_ablation(summaries):
    learned = {name: sorted([r for r in summaries if r["method"] == name], key=lambda r: number(r["achieved_bpp"]))
               for name in VARIANTS}
    if not all(len(rows) >= 2 for rows in learned.values()):
        return []
    low = max(number(rows[0]["achieved_bpp"]) for rows in learned.values())
    high = min(number(rows[-1]["achieved_bpp"]) for rows in learned.values())
    if high <= low:
        return []
    result = []
    for target in np.linspace(low, high, 4):
        for name, rows in learned.items():
            record = dict(method=name, interpolated_bpp=float(target),
                          interpolation="linear within measured dataset-average bpp range")
            for metric in ("roi_psnr", "background_psnr", "global_psnr"):
                record[metric] = float(np.interp(target, [number(r["achieved_bpp"]) for r in rows],
                                                [number(r[metric]) for r in rows]))
            result.append(record)
    return result
