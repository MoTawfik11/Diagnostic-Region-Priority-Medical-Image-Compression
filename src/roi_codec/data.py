"""Frozen manifest loading, patient leakage checks and paired image/mask loading."""
from .io import read_json
from pathlib import Path
import numpy as np
from PIL import Image


def read_manifest(path, split=None):
    path = Path(path).resolve()
    document = read_json(path)
    rows = document["images"]
    subjects = {}
    for row in rows:
        previous = subjects.setdefault(row["subject_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("Subject leakage in manifest")
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    if not rows:
        raise ValueError(f"Manifest contains no images for split {split!r}")
    root = (path.parent / document.get("root", "../..")).resolve()
    return root, rows, document


def load_pair(root, row):
    with Image.open(root / row["image"]) as image:
        x = np.array(image.convert("L"))
    with Image.open(root / row["mask"]) as image:
        mask = np.array(image.convert("L")) > 0
    if x.shape != mask.shape:
        raise ValueError("Image/mask shape mismatch")
    return x, mask
