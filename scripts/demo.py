"""Run a reproducible file encode/decode demo on the first validation image."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roi_codec.data import read_manifest, load_pair
from roi_codec.io import source_environment
from roi_codec.jpeg2000 import match_rate, decode
from roi_codec.metrics import evaluate, bpp
from roi_codec.experiments import comparison_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/manifests/lidc_700.json")
    parser.add_argument("--checkpoint", default="outputs/dataset_700/training/roi_gain/best.pt")
    parser.add_argument("--output", default="outputs/demo")
    args = parser.parse_args()
    start = time.perf_counter()
    print("Starting CPU demo. The first Python/PyTorch startup may take a moment.", flush=True)
    root, rows, _ = read_manifest(ROOT / args.manifest, "val")
    row = rows[0]
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = str((ROOT / args.checkpoint).resolve())
    encoded, decoded = output / "image.roic", output / "reconstruction.png"
    commands = [
        ["encode", "--checkpoint", checkpoint, "--image", str(root / row["image"]),
         "--mask", str(root / row["mask"]), "--gain", "1", "--roi-ratio", "4", "--output", str(encoded)],
        ["decode", "--checkpoint", checkpoint, "--input", str(encoded), "--output", str(decoded)]]
    for step, command in enumerate(commands, 1):
        print(f"[{step}/4] {'Encoding image' if step == 1 else 'Decoding compressed file'} on CPU...", flush=True)
        subprocess.run([sys.executable, "-m", "roi_codec.cli", *command], check=True, cwd=ROOT, env=source_environment(ROOT))
    original, mask = load_pair(root, row)
    with Image.open(decoded) as source:
        reconstruction = np.asarray(source.convert("L"))
    rate = bpp(encoded.stat().st_size, original.shape)
    print("[3/4] Matching JPEG2000 to the compressed file size...", flush=True)
    reference_payload, record = match_rate(original, rate)
    reference, _ = decode(reference_payload)
    (output / "matched.jp2").write_bytes(reference_payload)
    record.update(image_id=row["id"], learned_bytes=encoded.stat().st_size, learned_bpp=rate,
                  learned_metrics=evaluate(original / 255, reconstruction / 255, mask),
                  jpeg2000_metrics=evaluate(original / 255, reference / 255, mask),
                  note="Decoder subprocess received only checkpoint and encoded file")
    (output / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("[4/4] Saving metrics and comparison image...", flush=True)
    comparison_figure(original, mask, reconstruction, reference, rate, record["achieved_bpp"], output / "comparison.png")
    print(f"Demo image: {row['id']}; learned file: {encoded.stat().st_size} bytes ({rate:.4f} bpp)")
    print(f"View: {output / 'comparison.png'}")
    print(f"Completed in {time.perf_counter() - start:.1f} seconds.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Demo interrupted.") from None
