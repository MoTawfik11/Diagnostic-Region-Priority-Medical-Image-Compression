"""Regional metrics on the same normalized reference, with explicit empty regions."""
import math
import numpy as np
from skimage.metrics import structural_similarity


def evaluate(reference, reconstruction, mask):
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(reconstruction, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if x.ndim != 2 or x.shape != y.shape or x.shape != m.shape:
        raise ValueError("Expected same-shaped two-dimensional image, reconstruction and mask")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Images must be finite")
    if x.min() < 0 or x.max() > 1 or y.min() < 0 or y.max() > 1:
        raise ValueError("Images must be normalized to [0, 1]")
    if min(x.shape) < 7:
        raise ValueError("Images must be at least 7x7 for the fixed SSIM window")
    error = np.square(x - y)
    _, ssim_map = structural_similarity(x, y, data_range=1.0, win_size=7, full=True)
    valid = np.zeros(x.shape, dtype=bool)
    valid[3:-3, 3:-3] = True
    result = {"pixels": int(x.size), "roi_pixels": int(m.sum()), "roi_fraction": float(m.mean())}
    for name, region in (("global", np.ones_like(m)), ("roi", m), ("background", ~m)):
        count = int(region.sum())
        mse = float(error[region].mean()) if count else None
        centers = region & valid
        result[f"{name}_mse"] = mse
        result[f"{name}_psnr"] = None if mse is None else (math.inf if mse == 0 else -10 * math.log10(mse))
        result[f"{name}_ssim"] = float(ssim_map[centers].mean()) if centers.any() else None
    return result


def bpp(encoded_bytes, shape):
    if encoded_bytes < 0 or len(shape) != 2 or min(shape) <= 0:
        raise ValueError("Invalid encoded size or image shape")
    return 8 * encoded_bytes / (shape[0] * shape[1])
