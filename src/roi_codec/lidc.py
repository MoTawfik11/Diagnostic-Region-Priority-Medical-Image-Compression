"""LIDC annotation rasterization and restoration of frozen DICOM instances."""
import io
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import pydicom
from PIL import Image, ImageDraw
import requests
from .io import sha256

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
NS = {"n": "http://www.nih.gov"}


def text(node, name, default=""):
    return node.findtext("n:" + name, default=default, namespaces=NS)


def annotation_index(archive):
    index = {}
    with zipfile.ZipFile(archive) as source:
        names = sorted(n for n in source.namelist() if n.lower().endswith(".xml"))
        # Updated corrected file takes precedence if it shares a series with an older file.
        names.sort(key=lambda n: ("correction" in n, n))
        for name in names:
            root = ET.fromstring(source.read(name))
            header = root.find("n:ResponseHeader", NS)
            if header is None:
                continue
            uid = text(header, "SeriesInstanceUid")
            slices = {}
            for reader, session in enumerate(root.findall("n:readingSession", NS)):
                for nodule in session.findall("n:unblindedReadNodule", NS):
                    # >=3-point polygons; point marks for small/non-nodules are not segmentations.
                    for roi in nodule.findall("n:roi", NS):
                        points = [(int(text(p, "xCoord")), int(text(p, "yCoord")))
                                  for p in roi.findall("n:edgeMap", NS)]
                        if len(points) < 3:
                            continue
                        sop = text(roi, "imageSOP_UID")
                        slices.setdefault(sop, []).append(dict(reader=reader, nodule=text(nodule, "noduleID"),
                            inclusion=text(roi, "inclusion").strip().upper() == "TRUE",
                            z=float(text(roi, "imageZposition")), points=points))
            if uid and slices:
                index[uid] = dict(xml=name, slices=slices)
    return index


def make_mask(shape, contours):
    h, w = shape
    groups = {}
    for contour in contours:
        if any(x < 0 or x >= w or y < 0 or y >= h for x, y in contour["points"]):
            raise ValueError("Annotation coordinates outside DICOM pixel grid")
        key = (contour["reader"], contour["nodule"])
        groups.setdefault(key, []).append(contour)
    union = np.zeros(shape, dtype=bool)
    for polygons in groups.values():
        positive = Image.new("1", (w, h))
        negative = Image.new("1", (w, h))
        for contour in polygons:
            canvas = positive if contour["inclusion"] else negative
            ImageDraw.Draw(canvas).polygon(contour["points"], fill=1)
        union |= np.asarray(positive, dtype=bool) & ~np.asarray(negative, dtype=bool)
    return union


def request(url, params=None):
    last = None
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=(15, 60))
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last = exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise last


def acquire(task, lower, upper, *, root):
    root = Path(root)
    subject, uid, sop, annotation, contours, split = task
    stem = subject + "_" + sop.split(".")[-1]
    dicom_path = root / "data/raw/dicom" / (stem + ".dcm")
    dicom_path.parent.mkdir(parents=True, exist_ok=True)
    if not dicom_path.exists():
        response = request(API + "/getSingleImage", {"SeriesInstanceUID": uid, "SOPInstanceUID": sop})
        content = response.content
        if zipfile.is_zipfile(io.BytesIO(content)):
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                members = [name for name in archive.namelist() if not name.endswith("/")]
                if len(members) != 1:
                    raise ValueError("Expected one instance")
                content = archive.read(members[0])
        # Validate identity before storing server response as a DICOM file.
        ds = pydicom.dcmread(io.BytesIO(content))
        if str(ds.SOPInstanceUID) != sop or str(ds.SeriesInstanceUID) != uid or str(ds.PatientID) != subject:
            raise ValueError("Downloaded DICOM identity mismatch")
        dicom_path.write_bytes(content)
    ds = pydicom.dcmread(dicom_path)
    if str(ds.SOPInstanceUID) != sop or str(ds.SeriesInstanceUID) != uid or str(ds.PatientID) != subject:
        raise ValueError("Cached DICOM identity mismatch")
    if ds.Modality != "CT" or ds.PhotometricInterpretation != "MONOCHROME2":
        raise ValueError("Only MONOCHROME2 CT supported")
    if abs(float(ds.ImagePositionPatient[2]) - contours[0]["z"]) > 0.05:
        raise ValueError("Annotation Z coordinate does not match DICOM")
    hu = ds.pixel_array.astype(np.float32) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
    image = np.rint(np.clip((hu - lower) / (upper - lower), 0, 1) * 255).astype(np.uint8)
    mask = make_mask(image.shape, contours)
    if not mask.any():
        raise ValueError("Selected annotation produced empty ROI")
    image_path = root / "data/processed/images" / (stem + ".png")
    mask_path = root / "data/processed/masks" / (stem + ".png")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
    return dict(id=stem, subject_id=subject, series_uid=uid, sop_uid=sop, annotation_xml=annotation,
                split=split, image=image_path.relative_to(root).as_posix(), mask=mask_path.relative_to(root).as_posix(),
                source_dicom=dicom_path.relative_to(root).as_posix(), source_sha256=sha256(dicom_path),
                image_sha256=sha256(image_path), mask_sha256=sha256(mask_path), shape=list(image.shape),
                roi_pixels=int(mask.sum()), contour_count=len(contours),
                pixel_spacing=[float(x) for x in ds.PixelSpacing], z=float(ds.ImagePositionPatient[2]))
