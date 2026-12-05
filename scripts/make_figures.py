"""Qualitative figures for the report: the best and worst images for one model, with every
available model's depth side by side and the obstacle / free-space overlays.

Examples:
  python scripts/make_figures.py --dataset nyu                     # ranks by the largest model found
  python scripts/make_figures.py --dataset kitti --rank-by DA3-SMALL --k 4
  python scripts/make_figures.py --dataset nyu --names 00012 00345 # specific images

Writes outputs/plots/examples_<dataset>_<best|worst|selected>.png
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
from src.metrics import align_median
from src.obstacles import classify, overlay

MODEL_ORDER = ["DA3-SMALL", "DA3-BASE", "DA3-LARGE", "DA3-GIANT", "DA3METRIC-LARGE", "DA3MONO-LARGE"]

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="nyu", choices=sorted(DATASETS))
ap.add_argument("--models", nargs="*", default=None, help="default: every model with predictions")
ap.add_argument("--rank-by", default=None, help="model whose AbsRel picks best/worst (default: largest)")
ap.add_argument("--k", type=int, default=3, help="images per figure")
ap.add_argument("--names", nargs="*", default=None, help="plot these images instead of best/worst")
ap.add_argument("--root", default=None)
args = ap.parse_args()

ds = get_dataset(args.dataset, args.root)
index = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(ds.rgb_paths)}
pred_root = f"outputs/preds/{args.dataset}"
models = args.models or sorted((m for m in os.listdir(pred_root) if os.path.isdir(f"{pred_root}/{m}")),
                               key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, m))
# default: the biggest relative-depth model available
rank_by = args.rank_by or next((m for m in ["DA3-GIANT", "DA3-LARGE", "DA3-BASE", "DA3-SMALL"]
                                if m in models), models[0])
os.makedirs("outputs/plots", exist_ok=True)


def depth_panel(ax, d, vmax, title):
    ax.imshow(np.where(d > 0, d, np.nan), cmap="turbo", vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=9)


def figure(names, label):
    cols = 3 + len(models)          # RGB, GT depth, each model, obstacle overlay for rank_by
    fig, axes = plt.subplots(len(names), cols, figsize=(2.6 * cols, 2.2 * len(names)), squeeze=False)
    for row, name in zip(axes, names):
        item = ds[index[name]]
        gt, mask, K = item["depth"], item["mask"], item["K"]
        H, W = gt.shape
        vmax = np.percentile(gt[mask], 98)
        row[0].imshow(item["rgb"]); row[0].set_title(f"{name} ({item['scene']})", fontsize=9)
        depth_panel(row[1], np.where(mask, gt, 0), vmax, "ground truth")
        rank_pred = None
        for ax, m in zip(row[2:], models):
            path = f"{pred_root}/{m}/{name}.npy"
            if not os.path.exists(path):
                ax.set_title(f"{m}: missing", fontsize=9)
                continue
            pred = align_median(load_prediction(path, m, K, H, W), gt, mask)
            err = np.mean(np.abs(pred[mask] - gt[mask]) / gt[mask])
            depth_panel(ax, pred, vmax, f"{m}\nAbsRel {err:.3f}")
            if m == rank_by:
                rank_pred = pred
        if rank_pred is not None:
            labels, _, _ = classify(rank_pred, K, (rank_pred > 0) & ds.crop_mask(H, W),
                                    safety_dist=ds.SAFETY_DIST, up=item["up"], **ds.OBSTACLE_KW)
            row[-1].imshow(overlay(item["rgb"], labels))
            row[-1].set_title(f"{rank_by} free (green)\n/ obstacles (red)", fontsize=9)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    out = f"outputs/plots/examples_{args.dataset}_{label}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("Saved", out)


if args.names:
    figure(args.names, "selected")
else:
    csv = f"outputs/results/depth_{args.dataset}_{rank_by}_median.csv"
    df = pd.read_csv(csv, dtype={"name": str}).sort_values("abs_rel")
    print(f"Ranking by {rank_by} AbsRel from {csv}")
    figure(list(df.name[:args.k]), "best")
    figure(list(df.name[-args.k:][::-1]), "worst")
