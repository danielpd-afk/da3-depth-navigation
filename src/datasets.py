"""Dataset loaders. Each item is a dict with:
  rgb_path : str               path to the RGB image (what DA3 takes as input)
  rgb      : (H, W, 3) uint8
  depth    : (H, W) float32    ground-truth depth in meters
  mask     : (H, W) bool       pixels to evaluate on
  K        : (3, 3) float32    camera intrinsics
  name     : str
"""
import glob
import os
import numpy as np
from PIL import Image


class NYUv2Test:
    """NYUv2 official test split (654 images), prepared by scripts/prepare_nyu.py."""

    # Standard NYUv2 Kinect RGB intrinsics
    K = np.array([[518.8579, 0.0, 325.5824],
                  [0.0, 519.4696, 253.7362],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    MIN_DEPTH, MAX_DEPTH = 1e-3, 10.0

    def __init__(self, root="data/nyu/test", eigen_crop=True):
        self.rgb_paths = sorted(glob.glob(os.path.join(root, "rgb", "*.png")))
        if not self.rgb_paths:
            raise FileNotFoundError(f"No images in {root}/rgb — run scripts/prepare_nyu.py first")
        self.root = root
        self.eigen_crop = eigen_crop

    def __len__(self):
        return len(self.rgb_paths)

    def __getitem__(self, i):
        rgb_path = self.rgb_paths[i]
        name = os.path.splitext(os.path.basename(rgb_path))[0]
        rgb = np.array(Image.open(rgb_path).convert("RGB"))
        depth = np.load(os.path.join(self.root, "depth", f"{name}.npy"))

        mask = (depth > self.MIN_DEPTH) & (depth < self.MAX_DEPTH)
        if self.eigen_crop:
            # standard Eigen crop: ignores the white border of NYU images
            crop = np.zeros_like(mask)
            crop[45:471, 41:601] = True
            mask &= crop

        return {"rgb_path": rgb_path, "rgb": rgb, "depth": depth,
                "mask": mask, "K": self.K.copy(), "name": name}
