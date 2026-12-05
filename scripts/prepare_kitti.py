"""Extract the KITTI Eigen test split into the same layout as NYUv2.

Inputs (download into data/kitti/, see README):
  raw/                       KITTI raw data, synced+rectified, for the Eigen test drives:
                               raw/2011_09_26/calib_cam_to_cam.txt
                               raw/2011_09_26/2011_09_26_drive_0002_sync/image_02/data/0000000069.png
  data_depth_annotated/      KITTI depth benchmark ground truth (train/ and val/ folders):
                               .../2011_09_26_drive_0002_sync/proj_depth/groundtruth/image_02/0000000069.png
  eigen_test_files.txt       the 697-image Eigen test list, one image per line, in either format:
                               "2011_09_26/2011_09_26_drive_0002_sync/image_02/data/0000000069.png ..."  (BTS / AdaBins)
                               "2011_09_26/2011_09_26_drive_0002_sync 0000000069 l"                   (monodepth2)

Outputs:
  data/kitti/test/rgb/00000.png ...    RGB images (~375x1242)
  data/kitti/test/depth/00000.npy ...  GT depth in meters, float32, 0 = no measurement
  data/kitti/test/meta.csv             name, drive, frame, fx, fy, cx, cy

Images without annotated ground truth are skipped (652 of 697 remain).

Run once:  python scripts/prepare_kitti.py
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/kitti/raw")
ap.add_argument("--gt", default="data/kitti/data_depth_annotated")
ap.add_argument("--split", default="data/kitti/eigen_test_files.txt")
ap.add_argument("--out", default="data/kitti/test")
args = ap.parse_args()

for sub in ("rgb", "depth"):
    os.makedirs(f"{args.out}/{sub}", exist_ok=True)


def read_calib(path):
    """K of the rectified left color camera (camera 2) from calib_cam_to_cam.txt."""
    with open(path) as f:
        for line in f:
            key, _, vals = line.partition(":")
            if key.strip() == "P_rect_02":
                P = np.array([float(v) for v in vals.split()]).reshape(3, 4)
                return P[:, :3]
    raise ValueError(f"P_rect_02 not found in {path}")


def find_gt(drive, frame):
    hits = glob.glob(os.path.join(args.gt, "*", drive, "proj_depth", "groundtruth", "image_02", f"{frame}.png"))
    return hits[0] if hits else None


def parse_split_line(line):
    """-> (date, drive, frame) for either split-file format."""
    tokens = line.split()
    parts = tokens[0].split("/")
    if len(parts) == 2:                                   # monodepth2: "<date>/<drive> <frame> l"
        return parts[0], parts[1], tokens[1].zfill(10)
    return parts[0], parts[1], os.path.splitext(parts[-1])[0]


with open(args.split) as f:
    entries = [parse_split_line(line) for line in f if line.strip()]
print(f"{len(entries)} images in the split")

meta, calib_cache, missing = [], {}, 0
for date, drive, frame in entries:
    rgb_path = os.path.join(args.raw, date, drive, "image_02", "data", f"{frame}.png")
    gt_path = find_gt(drive, frame)
    if gt_path is None or not os.path.exists(rgb_path):
        missing += 1
        continue
    if date not in calib_cache:
        calib_cache[date] = read_calib(os.path.join(args.raw, date, "calib_cam_to_cam.txt"))
    K = calib_cache[date]

    name = f"{len(meta):05d}"
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    depth = np.array(Image.open(gt_path), dtype=np.float32) / 256.0   # uint16 PNG, 0 = invalid
    assert depth.shape == rgb.shape[:2], (depth.shape, rgb.shape, drive, frame)
    Image.fromarray(rgb).save(f"{args.out}/rgb/{name}.png")
    np.save(f"{args.out}/depth/{name}.npy", depth)
    meta.append({"name": name, "drive": drive, "frame": frame, "scene_type": "street",
                 "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]})
    if len(meta) % 50 == 0:
        print(f"  {len(meta)} done")

pd.DataFrame(meta).to_csv(f"{args.out}/meta.csv", index=False)
print(f"Done -> {args.out}: {len(meta)} images ({missing} skipped: no annotated GT or missing RGB)")
