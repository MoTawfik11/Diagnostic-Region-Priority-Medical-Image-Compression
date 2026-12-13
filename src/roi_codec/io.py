"""Shared file I/O for experiment records and reproducibility checks."""
import csv
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot write an empty result table")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def protect_outputs(directory, markers, *, overwrite=False):
    """Refuse to replace recorded work unless the caller explicitly permits it."""
    directory = Path(directory)
    occupied = [name for name in markers if (directory / name).exists()]
    if occupied and not overwrite:
        raise FileExistsError(
            f"Recorded outputs already exist in {directory}: {', '.join(occupied)}. "
            "Choose a new output directory or explicitly pass --overwrite."
        )


def source_environment(root):
    """Make subprocess module execution use this checkout, including after copying it."""
    environment = os.environ.copy()
    source = str(Path(root).resolve() / "src")
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = source + (os.pathsep + existing if existing else "")
    return environment
