"""Measured bitstream evaluation, dataset audit and exportable research figures."""
import json
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from .data import read_manifest, load_pair
from .metrics import evaluate, bpp
from .jpeg2000 import match_rate, decode as decode_jp2
from .bitstream import compress, decompress, load_checkpoint
from .io import write_csv, protect_outputs, sha256
from .analysis import summarize_records


def audit(args):
    root, rows, document = read_manifest(args.manifest)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    for row in rows:
        image, mask = load_pair(root, row)
        for key in ("image", "mask"):
            if row.get(key + "_sha256") and sha256(root / row[key]) != row[key + "_sha256"]:
                errors.append(row["id"] + ": " + key + " hash mismatch")
        if image.shape != tuple(row["shape"]) or int(mask.sum()) != row["roi_pixels"]:
            errors.append(row["id"] + ": shape/area mismatch")
    summary = dict(images=len(rows), subjects=len({r["subject_id"] for r in rows}), errors=errors,
                   splits={s: dict(images=sum(r["split"] == s for r in rows),
                                   subjects=len({r["subject_id"] for r in rows if r["split"] == s}))
                           for s in ("train", "val", "test")},
                   roi_fraction_min=min(r["roi_pixels"] / np.prod(r["shape"]) for r in rows),
                   roi_fraction_max=max(r["roi_pixels"] / np.prod(r["shape"]) for r in rows),
                   roi_rule=document.get("roi_rule"), manifest_sha256=sha256(args.manifest))
    (output / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Spread the contact sheet over subjects; this audit is geometry QA, not model tuning.
    selected, subjects = [], set()
    for row in rows:
        if row["subject_id"] not in subjects:
            subjects.add(row["subject_id"])
            selected.append(row)
        if len(selected) >= 12:
            break
    fig, axes = plt.subplots(len(selected), 2, figsize=(9, 3.4 * len(selected)), squeeze=False)
    for axrow, row in zip(axes, selected):
        image, mask = load_pair(root, row)
        yy, xx = np.nonzero(mask)
        for ax in axrow:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.contour(mask, levels=[0.5], colors=["#51ff7a"], linewidths=0.7)
            ax.axis("off")
        axrow[0].set_title(row["subject_id"] + " | " + row["split"])
        margin = 20
        axrow[1].set_xlim(max(0, xx.min() - margin), min(image.shape[1], xx.max() + margin))
        axrow[1].set_ylim(min(image.shape[0], yy.max() + margin), max(0, yy.min() - margin))
        axrow[1].set_title(f"Annotation union: {mask.sum()} pixels")
    fig.suptitle("LIDC-IDRI geometric mask audit — windowed 8-bit images", y=1)
    fig.tight_layout()
    fig.savefig(output / "overlays.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)
    if errors:
        raise ValueError("Dataset audit failed")


def baseline(args):
    protect_outputs(args.output, ("per_image.csv", "summary.csv", "bitstreams"),
                    overwrite=getattr(args, "overwrite", False))
    root, rows, _ = read_manifest(args.manifest, args.split)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for i, row in enumerate(rows):
        image, mask = load_pair(root, row)
        for target in args.rates:
            payload, record = match_rate(image, target)
            reconstruction, seconds = decode_jp2(payload)
            record.update(evaluate(image / 255, reconstruction / 255, mask))
            record.update(id=row["id"], subject_id=row["subject_id"], split=row["split"], method="jpeg2000",
                          total_bytes=len(payload), decode_seconds=seconds)
            results.append(record)
            if args.save_bitstreams:
                folder = output / "bitstreams" / f"{target:g}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / (row["id"] + ".jp2")).write_bytes(payload)
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(f"JPEG2000: {i + 1}/{len(rows)} images", flush=True)
    write_csv(output / "per_image.csv", results)
    summarize(results, output)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def compare(args):
    protect_outputs(args.output, ("per_image.csv", "summary.csv", "bitstreams"),
                    overwrite=getattr(args, "overwrite", False))
    root, rows, _ = read_manifest(args.manifest, args.split)
    model, checkpoint = load_checkpoint(args.checkpoint, args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    ratio = args.roi_ratio if args.roi_ratio is not None else checkpoint["training_config"]["roi_ratio"]
    results = []
    # Warm up neural execution before collecting timing; entropy coding remains on CPU.
    first, first_mask = load_pair(root, rows[0])
    model(torch.from_numpy(first.astype(np.float32) / 255)[None, None].to(args.device),
          torch.from_numpy(first_mask.astype(np.float32))[None, None].to(args.device), args.gains[0], ratio)
    sync(args.device)
    for i, row in enumerate(rows):
        image, mask = load_pair(root, row)
        x = torch.from_numpy(image.astype(np.float32) / 255)[None, None].to(args.device)
        m = torch.from_numpy(mask.astype(np.float32))[None, None].to(args.device)
        for gain in args.gains:
            sync(args.device)
            start = time.perf_counter()
            payload, sizes = compress(model, x, m, gain, ratio)
            sync(args.device)
            encode_seconds = time.perf_counter() - start
            start = time.perf_counter()
            reconstruction = decompress(model, payload)
            sync(args.device)
            decode_seconds = time.perf_counter() - start
            # Quantize display output consistently with the baseline's uint8 output.
            decoded = np.rint(reconstruction[0, 0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            rate = bpp(len(payload), image.shape)
            estimated = float(model(x, m, gain, ratio)["estimated_bpp"].detach())
            record = dict(id=row["id"], subject_id=row["subject_id"], split=row["split"], method=args.label,
                          gain=gain, roi_ratio=ratio, achieved_bpp=rate, estimated_latent_bpp=estimated,
                          encode_seconds=encode_seconds, decode_seconds=decode_seconds, device=args.device, **sizes,
                          **evaluate(image / 255, decoded / 255, mask))
            results.append(record)
            baseline_payload, base = match_rate(image, rate)
            base_image, seconds = decode_jp2(baseline_payload)
            base.update(id=row["id"], subject_id=row["subject_id"], split=row["split"], method="jpeg2000",
                        gain=gain, total_bytes=len(baseline_payload), decode_seconds=seconds, device="cpu",
                        **evaluate(image / 255, base_image / 255, mask))
            results.append(base)
            if args.save_bitstreams:
                folder = output / "bitstreams" / f"{gain:g}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / (row["id"] + ".roic")).write_bytes(payload)
                (folder / (row["id"] + ".jp2")).write_bytes(baseline_payload)
            if i == 0:
                comparison_figure(image, mask, decoded, base_image, rate, base["achieved_bpp"], output / f"comparison_gain_{gain:g}.png")
        if (i + 1) % 5 == 0 or i + 1 == len(rows):
            print(f"Comparison: {i + 1}/{len(rows)} images", flush=True)
        # Persist completed comparisons so an interrupted long evaluation is still inspectable.
        write_csv(output / "per_image.csv", results)
    metadata = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                    manifest_sha256=sha256(args.manifest), parameter_count=sum(p.numel() for p in model.parameters()),
                    checkpoint_bytes=Path(args.checkpoint).stat().st_size, device=args.device, roi_ratio=ratio,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    summarize(results, output)


def summarize(rows, output):
    summaries = summarize_records(rows)
    write_csv(output / "summary.csv", summaries)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for method in sorted({r["method"] for r in summaries}):
        group = sorted((r for r in summaries if r["method"] == method), key=lambda r: r["achieved_bpp"])
        for ax, metric in zip(axes, ("roi_psnr", "background_psnr", "global_psnr")):
            ax.plot([r["achieved_bpp"] for r in group], [r[metric] for r in group], "o-", label=method)
            ax.set(xlabel="Measured total bpp", ylabel=metric.replace("_", " ").upper() + " (dB)")
            ax.grid(alpha=0.3)
            ax.legend()
    fig.tight_layout()
    fig.savefig(output / "rate_distortion.png", dpi=160)
    plt.close(fig)


def comparison_figure(original, mask, learned, jpeg, learned_rate, jpeg_rate, path):
    yy, xx = np.nonzero(mask)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for column, (image, title) in enumerate(((original, "Reference"), (jpeg, f"JPEG2000: {jpeg_rate:.3f} bpp"),
                                            (learned, f"Learned: {learned_rate:.3f} bpp"))):
        for row in range(2):
            ax = axes[row, column]
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.contour(mask, levels=[0.5], colors=["#51ff7a"], linewidths=0.6)
            ax.axis("off")
            if row == 1 and len(yy):
                margin = 16
                ax.set_xlim(max(0, xx.min() - margin), min(image.shape[1], xx.max() + margin))
                ax.set_ylim(min(image.shape[0], yy.max() + margin), max(0, yy.min() - margin))
        axes[0, column].set_title(title)
    fig.suptitle("First manifest image: full slice and identical ROI view")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
