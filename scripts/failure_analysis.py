"""Descriptive case/ROI-size analysis; displays both extremes without hiding failures."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roi_codec.bitstream import load_checkpoint, decompress
from roi_codec.data import read_manifest, load_pair
from roi_codec.io import read_csv, write_csv, protect_outputs
from roi_codec.config import DEFAULT_RUNS_ROOT, DEFAULT_RESULTS_ROOT, DEFAULT_MANIFEST
from roi_codec.jpeg2000 import decode


def case_figure(original, mask, learned, jpeg, record, label, path):
    yy, xx = np.nonzero(mask)
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    for column, (image, title) in enumerate(((original, "Reference"),
            (jpeg, f"JPEG2000: {record['jpeg2000_bpp']:.3f} bpp"),
            (learned, f"Learned: {record['achieved_bpp']:.3f} bpp"))):
        for row in (0, 1):
            ax = axes[row, column]
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.contour(mask, levels=[.5], colors=["#51ff7a"], linewidths=.6)
            ax.axis("off")
            if row == 1:
                ax.set_xlim(max(0, xx.min()-16), min(original.shape[1], xx.max()+16))
                ax.set_ylim(min(original.shape[0], yy.max()+16), max(0, yy.min()-16))
        axes[0, column].set_title(title)
    jpeg_error = np.abs(jpeg.astype(float) - original)
    learned_error = np.abs(learned.astype(float) - original)
    maximum = max(1, jpeg_error.max(), learned_error.max())
    axes[2, 0].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[2, 0].set_title("Evaluation ROI")
    for ax, error, title in ((axes[2,1], jpeg_error, "JPEG2000 absolute error"),
                              (axes[2,2], learned_error, "Learned absolute error")):
        color = ax.imshow(error, cmap="magma", vmin=0, vmax=maximum)
        ax.set_title(title)
        fig.colorbar(color, ax=ax, fraction=.046, pad=.04, label="8-bit intensity units")
    for ax in axes[2]:
        ax.axis("off")
    fig.suptitle(f"{label.title()} low-rate case: ROI difference {record['roi_psnr_delta']:+.2f} dB")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--output", default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    folder = ROOT / args.runs_root / args.split / "roi_gain"
    destination = ROOT / args.output / args.split
    protect_outputs(destination, ("case_analysis.csv", "roi_size_analysis.csv"), overwrite=args.overwrite)
    destination.mkdir(parents=True, exist_ok=True)
    rows = read_csv(folder / "per_image.csv")
    baseline = {(r["id"], r["gain"]): r for r in rows if r["method"] == "jpeg2000"}
    cases = []
    for row in rows:
        if row["method"] != "roi_gain":
            continue
        other = baseline[row["id"], row["gain"]]
        cases.append(dict(id=row["id"], subject_id=row["subject_id"], gain=float(row["gain"]),
                          roi_pixels=int(row["roi_pixels"]), achieved_bpp=float(row["achieved_bpp"]),
                          jpeg2000_bpp=float(other["achieved_bpp"]), rate_matched=other["rate_matched"] == "True",
                          roi_psnr_delta=float(row["roi_psnr"]) - float(other["roi_psnr"]),
                          background_psnr_delta=float(row["background_psnr"]) - float(other["background_psnr"])))
    write_csv(destination / "case_analysis.csv", cases)
    strata = []
    for gain in (0.5, 1, 2, 4):
        for label, lower, upper in (("under_64_pixels", 0, 64), ("64_to_255_pixels", 64, 256), ("256_plus_pixels", 256, 10**9)):
            group = [r for r in cases if r["gain"] == gain and lower <= r["roi_pixels"] < upper and r["rate_matched"]]
            if group:
                strata.append(dict(gain=gain, roi_area_group=label, images=len(group),
                                   subjects=len({r["subject_id"] for r in group}),
                                   mean_roi_psnr_delta=float(np.mean([r["roi_psnr_delta"] for r in group])),
                                   mean_background_psnr_delta=float(np.mean([r["background_psnr_delta"] for r in group])),
                                   aggregation="descriptive image-level mean; no independence claim"))
    write_csv(destination / "roi_size_analysis.csv", strata)
    ordered = sorted((r for r in cases if r["gain"] == 0.5 and r["rate_matched"]), key=lambda r: r["roi_psnr_delta"])
    selected = [("worst", ordered[0]), ("median", ordered[len(ordered) // 2]), ("best", ordered[-1])]
    model, _ = load_checkpoint(ROOT / args.runs_root / "training/roi_gain/best.pt")
    torch.set_num_threads(4)
    root, images, _ = read_manifest(ROOT / args.manifest, args.split)
    lookup = {r["id"]: r for r in images}
    for label, row in selected:
        original, mask = load_pair(root, lookup[row["id"]])
        path = folder / "bitstreams/0.5" / (row["id"] + ".roic")
        reconstructed = decompress(model, path.read_bytes())[0, 0].numpy()
        reconstructed = np.rint(reconstructed * 255).clip(0, 255).astype(np.uint8)
        jpeg, _ = decode(path.with_suffix(".jp2").read_bytes())
        case_figure(original, mask, reconstructed, jpeg, row, label, destination / f"low_rate_{label}_case.png")
    note = ["# Descriptive failure and ROI-size analysis", "",
            "All cases and four gain settings are retained in case_analysis.csv. Area bins are fixed at <64, 64–255 and ≥256 pixels. ROI-size tables are descriptive image-level summaries, not independent patient confidence intervals.", "",
            "The figures below use the pre-specified lowest gain (0.5), select only pairs within the 2% rate tolerance, and display the worst, median and best ROI-PSNR differences. This exposes both failures and successes; it is not best-case-only reporting.", ""]
    for label, row in selected:
        note += [f"{label.title()} case: {row['id']}; ROI difference {row['roi_psnr_delta']:+.2f} dB; background difference {row['background_psnr_delta']:+.2f} dB; ROI area {row['roi_pixels']} pixels.", "",
                 f"![{label} case](low_rate_{label}_case.png)", ""]
    note += ["Nodule masks and pixel metrics do not establish clinical fidelity or diagnostic correctness. Possible mechanisms to investigate include small-ROI downsampling, transform capacity, coarse-map dilation and quantization; the plots alone do not prove which mechanism caused an individual result.", ""]
    (destination / "FAILURE_ANALYSIS.md").write_text("\n".join(note), encoding="utf-8")
    print(f"Case analysis: {len(cases)} rows; ROI-size strata: {len(strata)}; worst/median/best figures saved")


if __name__ == "__main__":
    main()
