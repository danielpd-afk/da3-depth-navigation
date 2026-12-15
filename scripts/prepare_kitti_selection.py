"""Prepare KITTI from the small official "depth selection" download (~2 GB) instead of the
full raw data. Same output layout as scripts/prepare_kitti.py, so everything downstream
(--dataset kitti) works unchanged.

Input: data_depth_selection.zip from the KITTI depth benchmark (cvlibs.net), unzipped so that
  data/kitti/depth_selection/val_selection_cropped/
      image/              2011_09_26_drive_0002_sync_image_0000000005_image_02.png
      groundtruth_depth/  2011_09_26_drive_0002_sync_groundtruth_depth_0000000005_image_02.png
      intrinsics/         2011_09_26_drive_0002_sync_image_0000000005_image_02.txt  (3x3 K, 9 numbers)

This is KITTI's official 1,000-image validation selection (1216x352 crops, densified lidar
ground truth). It is not the Eigen split that most monocular-depth papers report, so numbers
are comparable across our models but not directly with published Eigen-split tables.

Outputs:
  data/kitti/test/rgb/00000.png, data/kitti/test/depth/00000.npy (meters, 0 = no measurement),
  data/kitti/test/meta.csv (name, drive, frame, fx, fy, cx, cy)

Run once:  python scripts/prepare_kitti_selection.py            (all 1,000 images)
           python scripts/prepare_kitti_selection.py --every 2  (every 2nd image: 500)
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/kitti/depth_selection/val_selection_cropped")
ap.add_argument("--out", default="data/kitti/test")
ap.add_argument("--every", type=int, default=1, help="keep every N-th image (to make the set smaller)")
args = ap.parse_args()

images = sorted(glob.glob(os.path.join(args.src, "image", "*.png")))
if not images:
    raise FileNotFoundError(f"No images in {args.src}/image — unzip data_depth_selection.zip into data/kitti/")
images = images[::args.every]
print(f"{len(images)} images")

for sub in ("rgb", "depth"):
    os.makedirs(f"{args.out}/{sub}", exist_ok=True)

NAME_RE = re.compile(r"^(?P<drive>.+_sync)_image_(?P<frame>\d+)_image_0[23]$")
meta, missing = [], 0
for img_path in images:
    stem = os.path.splitext(os.path.basename(img_path))[0]
    m = NAME_RE.match(stem)
    gt_path = os.path.join(args.src, "groundtruth_depth", stem.replace("_image_", "_groundtruth_depth_", 1) + ".png")
    k_path = os.path.join(args.src, "intrinsics", stem + ".txt")
    if m is None or not (os.path.exists(gt_path) and os.path.exists(k_path)):
        missing += 1
        continue

    K = np.loadtxt(k_path).reshape(3, 3)
    rgb = np.array(Image.open(img_path).convert("RGB"))
    depth = np.array(Image.open(gt_path), dtype=np.float32) / 256.0   # uint16 PNG, 0 = invalid
    assert depth.shape == rgb.shape[:2], (depth.shape, rgb.shape, stem)

    name = f"{len(meta):05d}"
    Image.fromarray(rgb).save(f"{args.out}/rgb/{name}.png")
    np.save(f"{args.out}/depth/{name}.npy", depth)
    meta.append({"name": name, "drive": m["drive"], "frame": m["frame"], "scene_type": "street",
                 "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]})
    if len(meta) % 100 == 0:
        print(f"  {len(meta)} done")

pd.DataFrame(meta).to_csv(f"{args.out}/meta.csv", index=False)
print(f"Done -> {args.out}: {len(meta)} images ({missing} skipped: missing ground truth or intrinsics)")
