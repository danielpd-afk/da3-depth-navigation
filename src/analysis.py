"""Per-image attributes used to break results down (e.g. high- vs low-texture scenes)."""
import cv2
import numpy as np


def texture_score(rgb, mask=None):
    """Mean Sobel gradient magnitude of the grayscale image (0-255 scale), over `mask`.

    High = lots of edges and detail (bookshelves, clutter); low = large plain regions
    (white walls, floors), which are classically hard for depth estimation.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(mag[mask].mean() if mask is not None else mag.mean())


def texture_bins(scores, labels=("low", "medium", "high")):
    """Split per-image texture scores into equal-size tertiles."""
    import pandas as pd
    return pd.qcut(scores, q=len(labels), labels=list(labels))
