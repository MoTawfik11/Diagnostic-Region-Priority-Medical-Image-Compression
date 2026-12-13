"""Restore exactly the frozen manifest's instances, without resampling subjects."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roi_codec.lidc import annotation_index, acquire
from roi_codec.io import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/manifests/lidc_700.json")
    args = parser.parse_args()
    document = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
    archive = ROOT / "data/raw/lidc_annotations.zip"
    if sha256(archive) != document["annotation_archive_sha256"]:
        raise SystemExit("Annotation archive differs from the frozen dataset")
    index = annotation_index(archive)
    lower, upper = document["hu_bounds"]
    for i, row in enumerate(document["images"], 1):
        intact = all((ROOT / row[path_key]).exists() and sha256(ROOT / row[path_key]) == row[hash_key]
                     for path_key, hash_key in (("source_dicom", "source_sha256"), ("image", "image_sha256"), ("mask", "mask_sha256")))
        if intact:
            if i % 25 == 0 or i == len(document["images"]):
                print(f"Exact frozen-data reproduction: {i}/{len(document['images'])}", flush=True)
            continue
        entry = index[row["series_uid"]]
        task = (row["subject_id"], row["series_uid"], row["sop_uid"], entry["xml"],
                entry["slices"][row["sop_uid"]], row["split"])
        restored = acquire(task, lower, upper, root=ROOT)
        for key in ("source_sha256", "image_sha256", "mask_sha256"):
            if restored[key] != row[key]:
                raise SystemExit(f"Reproduction hash mismatch: {row['id']}, {key}")
        if i % 25 == 0 or i == len(document["images"]):
            print(f"Exact frozen-data reproduction: {i}/{len(document['images'])}", flush=True)
    print("All source, image and mask hashes match; the manifest was not modified")


if __name__ == "__main__":
    main()
