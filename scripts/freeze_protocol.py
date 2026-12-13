"""Record timestamped identifiers for a new run; never replace the original freeze."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roi_codec.io import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/dataset_700/protocol_freeze.json")
    parser.add_argument("--config", default="configs/experiments_700.json")
    parser.add_argument("--manifest", default="data/manifests/lidc_700.json")
    parser.add_argument("--method", default="docs/DATASET_700.md")
    parser.add_argument("--runs-root", default="outputs/dataset_700")
    args = parser.parse_args()
    destination = ROOT / args.output
    if destination.exists():
        raise SystemExit("Protocol freeze already exists; do not silently overwrite it")
    files = [args.config, args.manifest, args.method]
    files += [f"{args.runs_root}/training/{name}/best.pt" for name in ("uniform", "roi_loss", "roi_gain")]
    files += [path.relative_to(ROOT).as_posix() for path in sorted((ROOT / "src/roi_codec").glob("*.py"))]
    record = dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
                  files={name: sha256(ROOT / name) for name in files},
                  note="Snapshot created at the timestamp above; this alone does not establish when test results were first inspected. The original experiment freeze is preserved separately.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
