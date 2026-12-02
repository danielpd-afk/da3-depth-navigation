"""Extract the NYUv2 test split from the official labeled .mat file.

Inputs (download into data/nyu/):
  nyu_depth_v2_labeled.mat  (~2.8 GB)
  splits.mat                (official train/test split, 654 test images)

Outputs:
  data/nyu/test/rgb/00000.png ...    RGB images (480x640)
  data/nyu/test/depth/00000.npy ...  GT depth in meters, float32 (480x640)

Run once:  python scripts/prepare_nyu.py
"""
import os
import argparse
import numpy as np
import h5py
import scipy.io
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--mat", default="data/nyu/nyu_depth_v2_labeled.mat")
ap.add_argument("--splits", default="data/nyu/splits.mat")
ap.add_argument("--out", default="data/nyu/test")
args = ap.parse_args()

os.makedirs(f"{args.out}/rgb", exist_ok=True)
os.makedirs(f"{args.out}/depth", exist_ok=True)

# testNdxs is 1-indexed (MATLAB) -> convert to 0-indexed
test_idx = scipy.io.loadmat(args.splits)["testNdxs"].ravel() - 1
print(f"{len(test_idx)} test images")

with h5py.File(args.mat, "r") as f:
    images = f["images"]   # stored as (N, 3, W, H) because MATLAB is column-major
    depths = f["depths"]   # stored as (N, W, H)
    for i, idx in enumerate(test_idx):
        rgb = np.transpose(images[idx], (2, 1, 0))            # -> (H, W, 3)
        depth = np.transpose(depths[idx], (1, 0)).astype(np.float32)  # -> (H, W)
        Image.fromarray(rgb).save(f"{args.out}/rgb/{i:05d}.png")
        np.save(f"{args.out}/depth/{i:05d}.npy", depth)
        if i % 50 == 0:
            print(f"  {i}/{len(test_idx)}")

print("Done ->", args.out)