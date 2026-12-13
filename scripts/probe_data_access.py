"""Bounded connectivity probe; stores official public annotations and provenance pages."""
from pathlib import Path
import hashlib
import json
import zipfile
import io
from datetime import datetime, timezone
import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw"
URLS = {
    "lidc_annotations.zip": "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip",
    "collection.html": "https://www.cancerimagingarchive.net/collection/lidc-idri/",
    "usage-policy.html": "https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/",
    "license.html": "https://creativecommons.org/licenses/by/3.0/legalcode.en",
    "disclaimer.html": "https://www.cancerimagingarchive.net/disclaimer/",
    "series-probe.json": "https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries?Collection=LIDC-IDRI&PatientID=LIDC-IDRI-0001&format=json",
}

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in URLS.items():
        path = DEST / name
        try:
            if path.exists():
                data = path.read_bytes()
                status = "cached"
            else:
                response = requests.get(url, timeout=(15, 45))
                response.raise_for_status()
                data = response.content
                if len(data) > 20_000_000:
                    raise ValueError("Probe response exceeds 20 MB")
                if name.endswith('.zip'):
                    zipfile.ZipFile(io.BytesIO(data)).testzip()
                if name.endswith('.json'):
                    json.loads(data)
                path.write_bytes(data)
                status = response.status_code
            record = dict(file=name, url=url, status=status, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                          checked_utc=datetime.now(timezone.utc).isoformat())
        except Exception as exc:
            record = dict(file=name, url=url, error=str(exc))
        print(json.dumps(record), flush=True)
        records.append(record)
    (DEST / "access-probe.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
