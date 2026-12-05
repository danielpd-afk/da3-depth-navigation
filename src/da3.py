"""Helpers for turning saved DA3 outputs into depth maps aligned with the ground truth."""
import cv2
import numpy as np


def is_raw_metric(model_tag):
    """Standalone DA3METRIC-* checkpoints output *canonical* depth that still has to be scaled
    by focal/300. (DA3NESTED-* does this scaling internally, so its output is already metric.)"""
    tag = model_tag.upper()
    return "METRIC" in tag and "NESTED" not in tag


def load_prediction(pred_path, model_tag, K, H, W):
    """Load a raw prediction saved at DA3's processing resolution and return (H, W) depth.

    DA3's default preprocessing (upper_bound_resize) resizes the full frame without cropping,
    so a plain resize back to (H, W) is pixel-aligned with the GT.
    For raw metric models: metric_depth = focal_px * output / 300, with focal in pixels
    at the *processing* resolution (see depth_anything_3.utils.alignment.apply_metric_scaling).
    """
    pred = np.load(pred_path).astype(np.float32)
    ph, pw = pred.shape
    if is_raw_metric(model_tag):
        focal = 0.5 * (K[0, 0] * pw / W + K[1, 1] * ph / H)
        pred = pred * focal / 300.0
    return cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR)
