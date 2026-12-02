"""Depth evaluation metrics.

DA3-Small/Base/Large predict *relative* depth (correct up to an unknown scale),
so every prediction is aligned to the ground truth before computing errors.
"""
import numpy as np


def align_median(pred, gt, mask):
    """Scale pred so its median matches the GT median over valid pixels."""
    scale = np.median(gt[mask]) / np.median(pred[mask])
    return pred * scale


def align_scale_shift(pred, gt, mask):
    """Least-squares fit of gt ≈ s * pred + t over valid pixels."""
    p, g = pred[mask].astype(np.float64), gt[mask].astype(np.float64)
    A = np.stack([p, np.ones_like(p)], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, g, rcond=None)
    return pred * s + t


ALIGNERS = {"median": align_median, "lstsq": align_scale_shift, "none": None}


def compute_metrics(pred, gt, mask, align="median", min_depth=1e-3, max_depth=10.0):
    """Return a dict of standard depth metrics for one image.

    pred, gt: (H, W) arrays of the same size (resize pred to gt first).
    mask:     (H, W) bool array of pixels with valid ground truth.
    """
    if ALIGNERS[align] is not None:
        pred = ALIGNERS[align](pred, gt, mask)
    # clamp to the evaluation range, as is standard practice
    pred = np.clip(pred, min_depth, max_depth)

    p, g = pred[mask], gt[mask]
    ratio = np.maximum(p / g, g / p)
    return {
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "sq_rel": float(np.mean((p - g) ** 2 / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "rmse_log": float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25 ** 2)),
        "delta3": float(np.mean(ratio < 1.25 ** 3)),
    }