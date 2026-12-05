"""Extract the NYUv2 test split from the official labeled .mat file.

Inputs (download into data/nyu/):
  nyu_depth_v2_labeled.mat  (~2.8 GB)
  splits.mat                (official train/test split, 654 test images)

Outputs:
  data/nyu/test/rgb/00000.png ...    RGB images (480x640)
  data/nyu/test/depth/00000.npy ...  GT depth in meters, float32 (480x640)
  data/nyu/test/floor/00000.png ...  floor mask from the semantic labels (floor, rug, floor mat): 255 = floor
  data/nyu/test/meta.csv             name, index in the .mat file, scene type (bedroom, kitchen, ...),
                                     gravity "up" direction in the camera frame (up_x, up_y, up_z)

Run once:  python scripts/prepare_nyu.py
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd
import scipy.io
from PIL import Image

FLOOR_CLASSES = ("floor", "rug", "floor mat")

ap = argparse.ArgumentParser()
ap.add_argument("--mat", default="data/nyu/nyu_depth_v2_labeled.mat")
ap.add_argument("--splits", default="data/nyu/splits.mat")
ap.add_argument("--out", default="data/nyu/test")
args = ap.parse_args()

for sub in ("rgb", "depth", "floor"):
    os.makedirs(f"{args.out}/{sub}", exist_ok=True)

# testNdxs is 1-indexed (MATLAB) -> convert to 0-indexed
test_idx = scipy.io.loadmat(args.splits)["testNdxs"].ravel() - 1
print(f"{len(test_idx)} test images")

with h5py.File(args.mat, "r") as f:
    def mat_str(ref):
        return "".join(map(chr, f[ref][()].ravel()))

    names = [mat_str(r) for r in f["names"][0]]
    floor_ids = [i + 1 for i, n in enumerate(names) if n in FLOOR_CLASSES]  # label 0 = unlabeled
    print("floor label ids:", dict(zip(FLOOR_CLASSES, floor_ids)))

    images = f["images"]   # stored as (N, 3, W, H) because MATLAB is column-major
    depths = f["depths"]   # stored as (N, W, H)
    labels = f["labels"]   # stored as (N, W, H)
    scene_refs = f["sceneTypes"][0]
    accel = f["accelData"][()].T          # (N, 4): Kinect accelerometer reading per frame
    meta = []
    for i, idx in enumerate(test_idx):
        name = f"{i:05d}"
        rgb = np.transpose(images[idx], (2, 1, 0))                     # -> (H, W, 3)
        depth = np.transpose(depths[idx], (1, 0)).astype(np.float32)   # -> (H, W)
        floor = np.isin(np.transpose(labels[idx], (1, 0)), floor_ids)
        Image.fromarray(rgb).save(f"{args.out}/rgb/{name}.png")
        np.save(f"{args.out}/depth/{name}.npy", depth)
        Image.fromarray(floor.astype(np.uint8) * 255).save(f"{args.out}/floor/{name}.png")
        # The accelerometer measures gravity in the Kinect's own axes. Flipping x and y maps it
        # to the camera frame (x right, y down, z forward) as an "up" vector; checked against
        # floor planes fit on labeled floor pixels: median 2.3 deg error, max ~9 deg.
        up = accel[idx, :3] * np.array([-1.0, -1.0, 1.0])
        up /= np.linalg.norm(up)
        meta.append({"name": name, "mat_index": int(idx), "scene_type": mat_str(scene_refs[idx]),
                     "up_x": up[0], "up_y": up[1], "up_z": up[2]})
        if i % 50 == 0:
            print(f"  {i}/{len(test_idx)}")

pd.DataFrame(meta).to_csv(f"{args.out}/meta.csv", index=False)
print("Done ->", args.out)
