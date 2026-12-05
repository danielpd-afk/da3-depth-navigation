"""Dataset loaders. Each item is a dict with:
  rgb_path : str               path to the RGB image (what DA3 takes as input)
  rgb      : (H, W, 3) uint8
  depth    : (H, W) float32    ground-truth depth in meters (0 where there is no measurement)
  mask     : (H, W) bool       pixels to evaluate on
  K        : (3, 3) float32    camera intrinsics
  name     : str
  floor    : (H, W) bool or None  semantic "floor" label (NYUv2 only), used for the reference ground plane
  scene    : str                  scene type, e.g. "bedroom" ("" if unknown)
  up       : (3,) float or None   gravity "up" direction in the camera frame, if known

Both datasets are first converted to the same on-disk layout by scripts/prepare_*.py:
  <root>/rgb/<name>.png, <root>/depth/<name>.npy, <root>/meta.csv  (+ <root>/floor/<name>.png for NYUv2)
"""
import glob
import os

import numpy as np
import pandas as pd
from PIL import Image


class _PreparedDataset:
    MIN_DEPTH, MAX_DEPTH = 1e-3, 10.0
    # default obstacle-pipeline settings for this kind of scene (see src/obstacles.classify)
    OBSTACLE_KW = {}
    SAFETY_DIST = 3.0

    def __init__(self, root, prepare_script):
        self.rgb_paths = sorted(glob.glob(os.path.join(root, "rgb", "*.png")))
        if not self.rgb_paths:
            raise FileNotFoundError(f"No images in {root}/rgb — run {prepare_script} first")
        self.root = root
        meta_path = os.path.join(root, "meta.csv")
        self.meta = {}
        if os.path.exists(meta_path):
            df = pd.read_csv(meta_path, dtype={"name": str})
            self.meta = {r["name"]: r for r in df.to_dict("records")}

    def __len__(self):
        return len(self.rgb_paths)

    def crop_mask(self, H, W):
        return np.ones((H, W), dtype=bool)

    def intrinsics(self, name, meta):
        raise NotImplementedError

    def up(self, meta):
        if meta and "up_x" in meta:
            return np.array([meta["up_x"], meta["up_y"], meta["up_z"]], dtype=np.float64)
        return None

    def __getitem__(self, i):
        rgb_path = self.rgb_paths[i]
        name = os.path.splitext(os.path.basename(rgb_path))[0]
        meta = self.meta.get(name, {})
        rgb = np.array(Image.open(rgb_path).convert("RGB"))
        depth = np.load(os.path.join(self.root, "depth", f"{name}.npy")).astype(np.float32)
        H, W = depth.shape
        mask = (depth > self.MIN_DEPTH) & (depth < self.MAX_DEPTH) & self.crop_mask(H, W)

        floor_path = os.path.join(self.root, "floor", f"{name}.png")
        floor = np.array(Image.open(floor_path)) > 0 if os.path.exists(floor_path) else None

        return {"rgb_path": rgb_path, "rgb": rgb, "depth": depth, "mask": mask,
                "K": self.intrinsics(name, meta), "name": name, "floor": floor,
                "scene": str(meta.get("scene_type", "")), "up": self.up(meta)}


class NYUv2Test(_PreparedDataset):
    """NYUv2 official test split (654 indoor images), prepared by scripts/prepare_nyu.py."""

    # Standard NYUv2 Kinect RGB intrinsics
    K = np.array([[518.8579, 0.0, 325.5824],
                  [0.0, 519.4696, 253.7362],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    MIN_DEPTH, MAX_DEPTH = 1e-3, 10.0
    SAFETY_DIST = 3.0
    OBSTACLE_KW = dict(floor_tol=0.10, min_obstacle_h=0.15, max_obstacle_h=2.0)

    def __init__(self, root="data/nyu/test", eigen_crop=True):
        super().__init__(root, "scripts/prepare_nyu.py")
        self.eigen_crop = eigen_crop

    def crop_mask(self, H, W):
        crop = np.zeros((H, W), dtype=bool)
        if self.eigen_crop:
            crop[45:471, 41:601] = True    # standard Eigen crop: ignores the white border of NYU images
        else:
            crop[:] = True
        return crop

    def intrinsics(self, name, meta):
        return self.K.copy()


class KITTIEigenTest(_PreparedDataset):
    """KITTI Eigen test split (outdoor driving), with the densified "annotated" depth maps from
    the KITTI depth benchmark as ground truth (652 of the 697 Eigen test images have them).
    Prepared by scripts/prepare_kitti.py."""

    MIN_DEPTH, MAX_DEPTH = 1e-3, 80.0
    SAFETY_DIST = 10.0
    # roads are noisier and lidar is sparse: a looser floor tolerance; curbs (~15 cm) are not
    # obstacles for a car; trucks and buses can be ~4 m tall
    OBSTACLE_KW = dict(floor_tol=0.20, min_obstacle_h=0.30, max_obstacle_h=4.0)

    def __init__(self, root="data/kitti/test", garg_crop=True):
        super().__init__(root, "scripts/prepare_kitti.py")
        self.garg_crop = garg_crop

    def crop_mask(self, H, W):
        crop = np.zeros((H, W), dtype=bool)
        if self.garg_crop:   # standard Garg crop: drops the sky-heavy top and the image borders
            crop[int(0.40810811 * H):int(0.99189189 * H), int(0.03594771 * W):int(0.96405229 * W)] = True
        else:
            crop[:] = True
        return crop

    def intrinsics(self, name, meta):
        return np.array([[meta["fx"], 0.0, meta["cx"]],
                         [0.0, meta["fy"], meta["cy"]],
                         [0.0, 0.0, 1.0]], dtype=np.float32)

    def up(self, meta):
        # The KITTI cameras are rigidly mounted roughly level on the car, so "up" is known
        # from the mounting rather than from an IMU.
        return np.array([0.0, -1.0, 0.0])


DATASETS = {"nyu": NYUv2Test, "kitti": KITTIEigenTest}


def get_dataset(name, root=None):
    cls = DATASETS[name]
    return cls() if root is None else cls(root)
