"""Evaluate DA3-driven obstacle / free-space detection.

Uses predictions already saved by scripts/eval_depth.py (no model needed, CPU-only).
For each image:
  reference labels  = GT depth + a reference ground plane
                        NYUv2: fit on pixels *semantically labeled floor* (images with too
                               little visible floor are skipped: no reliable reference)
                        KITTI: RANSAC on the lidar ground truth (the road dominates the view)
  predicted labels  = DA3 depth + label-free RANSAC ground plane (lowest horizontal surface,
                      with gravity from the accelerometer / camera mounting)
Obstacles are scored within the safety distance; free space at any distance.

Examples:
  python scripts/eval_obstacles.py --dataset nyu --model DA3-SMALL --n 20 --vis 5
  python scripts/eval_obstacles.py --dataset nyu --model DA3METRIC-LARGE --align none
  python scripts/eval_obstacles.py --dataset kitti --model DA3-LARGE
  python scripts/eval_obstacles.py --dataset nyu --model DA3-LARGE --strategy largest --no-gravity  # ablation
  python scripts/eval_obstacles.py --dataset nyu --model DA3-LARGE --strategy threshold   # baseline: no ground removal
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.da3 import load_prediction
from src.datasets import DATASETS, get_dataset
from src.metrics import ALIGNERS
from src.obstacles import (backproject, classify, fit_floor_from_labels, fit_ground_plane,
                           mask_metrics, overlay, plane_error, FREE, IGNORE, OBSTACLE)

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="nyu", choices=sorted(DATASETS))
ap.add_argument("--model", default="DA3-SMALL", help="folder name under outputs/preds/<dataset>/")
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--align", default="median", choices=["median", "lstsq", "none"],
                help="'none' for metric-depth models (no GT used = realistic setting)")
ap.add_argument("--safety", type=float, default=None,
                help="safety distance in meters (default: 3 for NYUv2, 10 for KITTI)")
ap.add_argument("--strategy", default="lowest", choices=["lowest", "largest", "threshold"],
                help="how the predicted ground plane is chosen among horizontal planes; "
                     "'threshold' = baseline without ground removal: every pixel closer than the "
                     "safety distance is an obstacle (and nothing is free space)")
ap.add_argument("--no-gravity", action="store_true",
                help="ignore the known gravity direction and assume a level camera (ablation)")
ap.add_argument("--vis", type=int, default=5, help="save figures for the first N images")
ap.add_argument("--root", default=None)
args = ap.parse_args()

if args.align == "none" and "METRIC" not in args.model.upper():
    print(f"WARNING: {args.model} predicts relative depth; without alignment its scale is arbitrary "
          "and metric thresholds (safety distance, obstacle height) are meaningless.")

ds = get_dataset(args.dataset, args.root)
safety = ds.SAFETY_DIST if args.safety is None else args.safety
n = len(ds) if args.n is None else min(args.n, len(ds))

config = f"{args.align}_{args.strategy}{'_nograv' if args.no_gravity else ''}_s{safety:g}"
pred_dir = f"outputs/preds/{args.dataset}/{args.model}"
vis_dir = f"outputs/vis/obstacles_{args.dataset}_{args.model}_{config}"
os.makedirs(vis_dir, exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)


def reference_plane(item):
    if item["floor"] is not None:                       # NYUv2: semantic floor labels
        return fit_floor_from_labels(item["depth"], item["K"], item["mask"], item["floor"])
    # KITTI: no labels; the road is the dominant horizontal surface in the lidar points
    return fit_ground_plane(backproject(item["depth"], item["K"]), item["mask"],
                            strategy="largest", up=item["up"], min_inlier_frac=0.2)


rows = []
for i in range(n):
    item = ds[i]
    pred_path = f"{pred_dir}/{item['name']}.npy"
    if not os.path.exists(pred_path):
        print(f"skip {item['name']}: no prediction (run eval_depth.py first)")
        continue

    gt, mask, K = item["depth"], item["mask"], item["K"]
    H, W = gt.shape
    pred = load_prediction(pred_path, args.model, K, H, W)
    if ALIGNERS[args.align] is not None:
        pred = ALIGNERS[args.align](pred, gt, mask)

    ref_plane = reference_plane(item)
    if ref_plane is None:
        print(f"skip {item['name']}: no reliable reference ground plane")
        continue
    ref_labels, _, _ = classify(gt, K, mask, safety_dist=safety, plane=ref_plane, **ds.OBSTACLE_KW)

    # the prediction is dense, so it can be classified everywhere; scoring only happens where
    # GT is valid. Same crop as the GT, so the RANSAC doesn't use e.g. NYU's white border.
    pred_valid = np.isfinite(pred) & (pred > 0) & ds.crop_mask(H, W)
    up = None if args.no_gravity else item["up"]
    if args.strategy == "threshold":
        # baseline: depth threshold only. classify() falls back to exactly this when given no plane.
        pred_labels = np.full(pred.shape, IGNORE, dtype=np.uint8)
        pred_labels[pred_valid & (pred < safety)] = OBSTACLE
        pred_plane = None
    else:
        pred_labels, pred_plane, _ = classify(pred, K, pred_valid, safety_dist=safety,
                                              strategy=args.strategy, up=up, **ds.OBSTACLE_KW)
    ang_err, h_err = plane_error(pred_plane, ref_plane)

    obs = mask_metrics(pred_labels == OBSTACLE, ref_labels == OBSTACLE, mask)
    free = mask_metrics(pred_labels == FREE, ref_labels == FREE, mask)
    row = {"name": item["name"], "scene": item["scene"],
           "pred_plane_found": pred_plane is not None,
           "plane_angle_err_deg": ang_err, "cam_height_err_m": h_err,
           "cam_height_rel_err": h_err / ref_plane[1],
           "obs_iou": obs["iou"], "obs_precision": obs["precision"], "obs_recall": obs["recall"],
           "free_iou": free["iou"], "free_precision": free["precision"], "free_recall": free["recall"]}
    rows.append(row)
    print(f"[{i + 1}/{n}] {item['name']}  obstacle IoU={row['obs_iou']:.3f}  "
          f"P={row['obs_precision']:.3f}  R={row['obs_recall']:.3f}  free IoU={row['free_iou']:.3f}  "
          f"ground err: {ang_err:.1f} deg, {h_err:.2f} m")

    if len(rows) <= args.vis:
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.6 * max(0.5, 4 * H / (3 * W))))
        ax[0].imshow(item["rgb"]); ax[0].set_title("RGB")
        ax[1].imshow(pred, cmap="turbo"); ax[1].set_title(f"{args.model} depth")
        ax[2].imshow(overlay(item["rgb"], ref_labels)); ax[2].set_title("Reference (from GT)")
        ax[3].imshow(overlay(item["rgb"], pred_labels))
        ax[3].set_title(f"Predicted  obstacle IoU={row['obs_iou']:.2f}")
        for a in ax:
            a.axis("off")
        plt.tight_layout()
        plt.savefig(f"{vis_dir}/{item['name']}.png", dpi=100)
        plt.close(fig)

df = pd.DataFrame(rows)
csv = f"outputs/results/obstacles_{args.dataset}_{args.model}_{config}.csv"
df.to_csv(csv, index=False)

print(f"\n=== Obstacle detection: {args.model} on {args.dataset}, {config} ===")
print(f"  images with a reference ground plane: {len(df)} of {n}"
      f"  (predicted ground found in {df['pred_plane_found'].sum()})")
print(f"  ground orientation correct (<5 deg): {(df['plane_angle_err_deg'] < 5).mean():.3f}")
for k in ["obs_iou", "obs_precision", "obs_recall", "free_iou", "free_precision", "free_recall",
          "plane_angle_err_deg", "cam_height_err_m", "cam_height_rel_err"]:
    print(f"  {k:20s} {df[k].mean():.4f}")
print("Saved", csv, "and figures in", vis_dir)
