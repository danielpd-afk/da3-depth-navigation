"""Obstacle / free-space mapping from a depth map.

Pipeline:
  depth (H, W) + intrinsics K
    -> back-project every pixel to a 3D point (camera frame: x right, y down, z forward)
    -> RANSAC-fit the ground plane (the lowest horizontal surface in the lower part of the image)
    -> height of every point above that plane
    -> label each pixel: FREE (floor), OBSTACLE (above floor and close), or IGNORE
"""
import numpy as np

IGNORE, FREE, OBSTACLE = 0, 1, 2


def backproject(depth, K):
    """(H, W) depth in meters -> (H, W, 3) points in the camera frame."""
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    return np.stack([x, y, depth], axis=-1).astype(np.float32)


def _plane_from_points(p):
    """Least-squares plane through points (N, 3): returns unit normal n and offset d, n·p + d = 0."""
    centroid = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - centroid, full_matrices=False)
    n = vt[-1]
    return n, -n @ centroid


def _ransac_horizontal_plane(pts, rng, iters, thresh, cos_max, up):
    """Best-supported plane whose normal is within the tilt limit of `up` and that lies
    below the camera. Returns (n, d, inlier_mask) with n oriented up, or None."""
    best_inliers, best_count = None, 0
    for _ in range(iters):
        sample = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(n)
        if norm < 1e-8:
            continue
        n /= norm
        d = -n @ sample[0]
        if d < 0:                            # orient so the camera is on the positive side
            n, d = -n, -d
        if n @ up < cos_max:                 # too steep (wall), or above the camera (ceiling)
            continue
        inliers = np.abs(pts @ n + d) < thresh
        count = inliers.sum()
        if count > best_count:
            best_count, best_inliers = count, inliers
    if best_inliers is None:
        return None

    n, d = _plane_from_points(pts[best_inliers])   # refine on all inliers
    for _ in range(2):                              # re-select inliers around the refined plane
        inl = np.abs(pts @ n + d) < thresh / 2
        if inl.sum() < 3:
            break
        n, d = _plane_from_points(pts[inl])
    if d < 0:
        n, d = -n, -d
    return n, d, np.abs(pts @ n + d) < thresh


def fit_ground_plane(points, valid, region=None, bottom_frac=0.5, strategy="lowest", up=None,
                     max_tilt_deg=None, iters=300, thresh=0.05, min_inlier_frac=0.05,
                     min_cam_height=None, max_planes=4, max_samples=20000, seed=0):
    """RANSAC ground-plane fit.

    points          (H, W, 3) back-projected points
    valid           (H, W) bool, pixels with usable depth
    region          optional (H, W) bool restricting which pixels may be used; by default
                    the bottom `bottom_frac` of the image, where the floor usually is
    strategy        "largest": the horizontal plane with the most inliers.
                    "lowest":  extract up to `max_planes` horizontal planes one after another
                               (sequential RANSAC) and keep the one farthest below the camera.
                    "largest" fails whenever a table, counter or bed covers more of the image
                    than the floor does; the floor is always the *lowest* horizontal surface.
    min_inlier_frac a plane needs at least this fraction of the candidate points
    up              gravity "up" direction in the camera frame (e.g. from an IMU/accelerometer).
                    If None, the camera is assumed level: up = (0, -1, 0), y pointing down.
    max_tilt_deg    candidate normals further than this from `up` are rejected (walls, cabinet
                    fronts). Default: 12 deg with a gravity vector, 40 deg without, since an
                    unknown camera pitch has to be tolerated (NYUv2 pitch is often 15-30 deg).
    min_cam_height  optional prior: reject planes less than this many meters below the camera
                    (only meaningful for metric / GT-aligned depth)

    Returns (n, d, inlier_frac) with n pointing up toward the camera, so that
    height = n·p + d is positive above the floor and d is the camera height; or None.
    """
    if region is None:
        H = points.shape[0]
        region = np.zeros_like(valid)
        region[int(H * (1 - bottom_frac)):] = True
    pts = points[valid & region]
    if len(pts) < 100:
        return None

    rng = np.random.default_rng(seed)
    if len(pts) > max_samples:
        pts = pts[rng.choice(len(pts), max_samples, replace=False)]
    n_total = len(pts)
    min_count = min_inlier_frac * n_total
    if max_tilt_deg is None:
        max_tilt_deg = 40.0 if up is None else 12.0
    up = np.array([0.0, -1.0, 0.0]) if up is None else np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    cos_max = np.cos(np.deg2rad(max_tilt_deg))

    planes = []
    remaining = pts
    for _ in range(max_planes if strategy == "lowest" else 1):
        if len(remaining) < max(3, min_count):
            break
        res = _ransac_horizontal_plane(remaining, rng, iters, thresh, cos_max, up)
        if res is None:
            break
        n, d, inl = res
        if inl.sum() < min_count:
            break
        planes.append((n, d, inl.sum() / n_total))
        remaining = remaining[~inl]

    if min_cam_height is not None:
        planes = [p for p in planes if p[1] >= min_cam_height]
    if not planes:
        return None
    if strategy == "lowest":
        return max(planes, key=lambda p: p[1])
    return planes[0]


def fit_floor_from_labels(depth, K, valid, floor_mask, min_pixels=2000, **ransac_kw):
    """Reference ground plane: RANSAC on GT depth, restricted to pixels semantically labeled
    floor. Returns None if too little floor is visible (the image then has no reliable
    reference and should be left out of obstacle/free-space scoring)."""
    region = valid & floor_mask
    if region.sum() < min_pixels:
        return None
    kw = dict(strategy="largest", min_inlier_frac=0.5)
    kw.update(ransac_kw)
    return fit_ground_plane(backproject(depth, K), valid, region=region, **kw)


def plane_error(plane, ref_plane):
    """(normal angle error in degrees, camera-height error in meters) between two planes."""
    if plane is None or ref_plane is None:
        return float("nan"), float("nan")
    cos = np.clip(plane[0] @ ref_plane[0], -1.0, 1.0)
    return float(np.degrees(np.arccos(cos))), float(abs(plane[1] - ref_plane[1]))


def classify(depth, K, valid, safety_dist=3.0, free_dist=None, floor_tol=0.10,
             min_obstacle_h=0.15, max_obstacle_h=2.0, plane=None, **ransac_kw):
    """Label every pixel as FREE, OBSTACLE or IGNORE.

    safety_dist     obstacles are only flagged closer than this (meters, along the viewing direction)
    free_dist       free space is labeled up to this distance (None = any distance). It must not
                    default to safety_dist: a camera ~1.3 m high only sees floor from ~2.5-3 m on,
                    so a 3 m cutoff would leave almost no free space to evaluate
    floor_tol       |height| below this counts as floor
    min_obstacle_h  height above the floor at which something becomes an obstacle
    max_obstacle_h  ignore things higher than this (ceilings, high shelves the robot passes under)
    plane           optionally pass a precomputed (n, d, frac) plane (e.g. from fit_floor_from_labels)
    ransac_kw       forwarded to fit_ground_plane (strategy, min_cam_height, ...)

    Returns (labels, plane, height). If no plane is found, falls back to the
    conservative choice: everything within safety_dist is an obstacle, nothing is free.
    """
    points = backproject(depth, K)
    if plane is None:
        plane = fit_ground_plane(points, valid, **ransac_kw)

    labels = np.full(depth.shape, IGNORE, dtype=np.uint8)
    near = valid & (depth < safety_dist)

    if plane is None:
        labels[near] = OBSTACLE
        return labels, None, None

    n, d, _ = plane
    height = points @ n + d
    in_free_range = valid if free_dist is None else valid & (depth < free_dist)
    labels[in_free_range & (np.abs(height) < floor_tol)] = FREE
    labels[near & (height >= min_obstacle_h) & (height <= max_obstacle_h)] = OBSTACLE
    return labels, plane, height


def mask_metrics(pred_mask, ref_mask, eval_mask):
    """IoU / precision / recall of a binary mask against a reference, over eval_mask pixels."""
    p, r = pred_mask[eval_mask], ref_mask[eval_mask]
    tp = np.sum(p & r)
    fp = np.sum(p & ~r)
    fn = np.sum(~p & r)
    nan = float("nan")
    return {
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else nan,
        "precision": tp / (tp + fp) if (tp + fp) else nan,   # low = many false alarms
        "recall": tp / (tp + fn) if (tp + fn) else nan,      # low = missed obstacles
    }


def overlay(rgb, labels, alpha=0.45):
    """RGB image with free space tinted green and obstacles tinted red."""
    out = rgb.astype(np.float32).copy()
    colors = {FREE: (0, 200, 0), OBSTACLE: (230, 0, 0)}
    for lab, c in colors.items():
        m = labels == lab
        out[m] = (1 - alpha) * out[m] + alpha * np.array(c, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)
