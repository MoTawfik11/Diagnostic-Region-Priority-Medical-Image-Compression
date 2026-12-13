"""Collect measured summaries and paired subject uncertainty; never invent results."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roi_codec.io import read_csv, write_csv, protect_outputs
from roi_codec.analysis import number, paired_intervals, interpolate_ablation
from roi_codec.config import DEFAULT_RUNS_ROOT, DEFAULT_RESULTS_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output", default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    destination = ROOT / args.output / args.split
    protect_outputs(destination, ("summary.csv", "paired_vs_jpeg2000.csv"), overwrite=args.overwrite)
    destination.mkdir(parents=True, exist_ok=True)
    summaries, differences = [], []
    for variant in ("uniform", "roi_loss", "roi_gain"):
        folder = ROOT / args.runs_root / args.split / variant
        if not (folder / "summary.csv").exists():
            continue
        rows = read_csv(folder / "summary.csv")
        for row in rows:
            row["comparison"] = variant
        summaries.extend(rows)
        differences.extend(paired_intervals(folder / "per_image.csv"))
        shutil.copy2(folder / "per_image.csv", destination / f"{variant}_per_image.csv")
        shutil.copy2(folder / "metadata.json", destination / f"{variant}_metadata.json")
        training = ROOT / args.runs_root / "training" / variant
        shutil.copy2(training / "history.csv", destination / f"{variant}_training_history.csv")
        shutil.copy2(training / "config.json", destination / f"{variant}_training_config.json")
    if not summaries:
        raise SystemExit("No completed experiment summaries found")
    write_csv(destination / "summary.csv", summaries)
    write_csv(destination / "paired_vs_jpeg2000.csv", differences)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for variant in ("uniform", "roi_loss", "roi_gain"):
        rows = sorted([r for r in summaries if r["method"] == variant], key=lambda r: number(r["achieved_bpp"]))
        if not rows:
            continue
        for ax, metric in zip(axes, ("roi_psnr", "background_psnr", "global_psnr")):
            ax.plot([number(r["achieved_bpp"]) for r in rows], [number(r[metric]) for r in rows], "o-", label=variant)
    # Each learned variant has its own image-wise matched JPEG2000 series; show all, labeled.
    for variant in ("uniform", "roi_loss", "roi_gain"):
        rows = sorted([r for r in summaries if r["comparison"] == variant and r["method"] == "jpeg2000"], key=lambda r: number(r["achieved_bpp"]))
        for ax, metric in zip(axes, ("roi_psnr", "background_psnr", "global_psnr")):
            if rows:
                ax.plot([number(r["achieved_bpp"]) for r in rows], [number(r[metric]) for r in rows], "--", alpha=.6, label=f"JPEG2000 matched to {variant}")
    for ax, label in zip(axes, ("ROI", "Background", "Global")):
        ax.set(xlabel="Measured total bpp", ylabel=label + " PSNR (dB)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(destination / "all_rate_distortion.png", dpi=160)
    plt.close(fig)
    ablation = interpolate_ablation(summaries)
    if ablation:
        write_csv(destination / "ablation_interpolated.csv", ablation)
    print(json.dumps(dict(comparisons=len(summaries), paired_rows=len(differences), output=str(destination)), indent=2))


if __name__ == "__main__":
    main()
