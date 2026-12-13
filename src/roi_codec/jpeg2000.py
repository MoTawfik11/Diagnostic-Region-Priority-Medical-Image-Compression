"""Uniform JPEG2000, always measuring the complete JP2 file."""
import io
import time
import numpy as np
from PIL import Image
from .metrics import bpp


def encode(image, reduction):
    x = np.asarray(image)
    if x.ndim != 2 or x.dtype != np.uint8 or reduction < 1:
        raise ValueError("Expected uint8 grayscale image and reduction >= 1")
    buffer = io.BytesIO()
    start = time.perf_counter()
    Image.fromarray(x).save(buffer, format="JPEG2000", irreversible=True,
                            quality_mode="rates", quality_layers=[float(reduction)],
                            num_resolutions=min(6, int(np.log2(min(x.shape))) + 1))
    return buffer.getvalue(), time.perf_counter() - start


def decode(payload):
    start = time.perf_counter()
    with Image.open(io.BytesIO(payload)) as image:
        result = np.array(image.convert("L"), copy=True)
    return result, time.perf_counter() - start


def match_rate(image, target_bpp, tolerance=0.02, steps=18):
    if not np.isfinite(target_bpp) or target_bpp <= 0:
        raise ValueError("Target bpp must be positive and finite")
    low, high = 1.0, 4096.0
    best = None
    # Endpoint evaluation exposes rates that cannot be attained due to headers/content.
    for reduction in (low, high):
        payload, elapsed = encode(image, reduction)
        rate = bpp(len(payload), image.shape)
        candidate = (abs(rate / target_bpp - 1), payload, reduction, rate, elapsed)
        if best is None or candidate[0] < best[0]:
            best = candidate
    for _ in range(steps):
        reduction = (low * high) ** 0.5
        payload, elapsed = encode(image, reduction)
        rate = bpp(len(payload), image.shape)
        candidate = (abs(rate / target_bpp - 1), payload, reduction, rate, elapsed)
        if candidate[0] < best[0]:
            best = candidate
        if rate > target_bpp:
            low = reduction
        else:
            high = reduction
        if best[0] <= tolerance:
            break
    mismatch, payload, reduction, rate, elapsed = best
    return payload, dict(achieved_bpp=rate, target_bpp=target_bpp, relative_rate_error=mismatch,
                         rate_matched=mismatch <= tolerance, reduction=reduction, encode_seconds=elapsed)
