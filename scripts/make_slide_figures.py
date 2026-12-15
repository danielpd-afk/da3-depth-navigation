"""Figures sized for the final presentation (dark background matching the slide theme).

Writes to outputs/slides/:
  obstacle_examples.png   indoor (NYUv2) + outdoor (KITTI): DA3 depth, depth-threshold baseline,
                          threshold + ground removal   (green = free space, red = obstacle)
  failure_case.png        an NYUv2 failure: RGB, sensor depth, DA3 depth, obstacle map
                          (default 00010: the Kinect sees through the windows while DA3 treats
                          them as wall; no floor visible, so the desk is labeled free space)
  scene_indoor.png / scene_outdoor.png   plain example frames for the motivation slide

Example images are picked automatically from the evaluation CSVs (largest gain from ground
removal among images where it works well); override with --nyu / --kitti / --failure.

  python scripts/make_slide_figures.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.da3 import load_prediction
from src.datasets import get_dataset
from src.metrics import align_median
from src.obstacles import IGNORE, OBSTACLE, classify, overlay

BG, FG = "#1B1F2A", "#FFFFFF"
MODEL = "DA3-LARGE"
SAFETY = {"nyu": 3.0, "kitti": 10.0}

ap = argparse.ArgumentParser()
ap.add_argument("--nyu", default=None)
ap.add_argument("--kitti", default=None)
ap.add_argument("--failure", default="00010", help="NYUv2 image for the failure case")
args = ap.parse_args()
OUT = "outputs/slides"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.facecolor": BG, "savefig.facecolor": BG, "text.color": FG, "font.size": 13})


def pick(ds_name):
    s = SAFETY[ds_name]
    ours = pd.read_csv(f"outputs/results/obstacles_{ds_name}_{MODEL}_median_lowest_s{s:g}.csv", dtype={"name": str})
    base = pd.read_csv(f"outputs/results/obstacles_{ds_name}_{MODEL}_median_threshold_s{s:g}.csv", dtype={"name": str})
    d = ours.merge(base[["name", "obs_iou"]], on="name", suffixes=("", "_base"))
    good = d[(d.obs_iou > 0.8) & (d.free_iou > 0.75)]
    return good.assign(gain=good.obs_iou - good.obs_iou_base).sort_values("gain").name.iloc[-1]


def load(ds, name):
    idx = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(ds.rgb_paths)}
    item = ds[idx[name]]
    H, W = item["depth"].shape
    pred = align_median(load_prediction(f"outputs/preds/{ds_key[id(ds)]}/{MODEL}/{name}.npy", MODEL, item["K"], H, W),
                        item["depth"], item["mask"])
    valid = (pred > 0) & ds.crop_mask(H, W)
    s = ds.SAFETY_DIST
    base = np.full(pred.shape, IGNORE, np.uint8)
    base[valid & (pred < s)] = OBSTACLE
    ours, _, _ = classify(pred, item["K"], valid, safety_dist=s, up=item["up"], **ds.OBSTACLE_KW)
    return item, pred, base, ours


def crop(img, ds_name):
    """Drop NYUv2's white image border (the standard Eigen crop) so panels look clean."""
    return img[45:471, 41:601] if ds_name == "nyu" else img


def show(ax, img, title=None, cmap=None, vmax=None):
    ax.imshow(img, cmap=cmap, vmin=0 if vmax else None, vmax=vmax)
    if title:
        ax.set_title(title, color=FG, fontsize=14, pad=6)
    ax.axis("off")


nyu, kitti = get_dataset("nyu"), get_dataset("kitti")
ds_key = {id(nyu): "nyu", id(kitti): "kitti"}
n_name, k_name = args.nyu or pick("nyu"), args.kitti or pick("kitti")
print("examples:", n_name, "(nyu)", k_name, "(kitti)")

# ---- obstacle examples: indoor row (3 panels, 4:3) + outdoor row (2 wide panels)
n_item, n_pred, n_base, n_ours = load(nyu, n_name)
k_item, k_pred, k_base, k_ours = load(kitti, k_name)
fig = plt.figure(figsize=(12.3, 5.35))
gs = fig.add_gridspec(2, 6, height_ratios=[3.07, 1.78], hspace=0.22, wspace=0.04,
                      left=0.045, right=0.995, top=0.94, bottom=0.01)
fig.text(0.015, 0.62, "Indoor (NYUv2)", rotation=90, va="center", ha="center", fontsize=14, color=FG)
fig.text(0.015, 0.17, "Outdoor (KITTI)", rotation=90, va="center", ha="center", fontsize=14, color=FG)
n_pred_c = crop(n_pred, "nyu")
show(fig.add_subplot(gs[0, 0:2]), n_pred_c, "DA3-Large depth", cmap="turbo", vmax=np.percentile(n_pred_c, 98))
show(fig.add_subplot(gs[0, 2:4]), crop(overlay(n_item["rgb"], n_base), "nyu"), "Depth threshold")
show(fig.add_subplot(gs[0, 4:6]), crop(overlay(n_item["rgb"], n_ours), "nyu"), "Threshold + ground removal")
show(fig.add_subplot(gs[1, 0:3]), overlay(k_item["rgb"], k_base), "Depth threshold")
show(fig.add_subplot(gs[1, 3:6]), overlay(k_item["rgb"], k_ours), "Threshold + ground removal")
fig.savefig(f"{OUT}/obstacle_examples.png", dpi=200)
plt.close(fig)

# ---- failure case
f_item, f_pred, _, f_ours = load(nyu, args.failure)
gt = crop(np.where(f_item["mask"], f_item["depth"], np.nan), "nyu")
vmax = np.nanpercentile(gt, 98)
fig, ax = plt.subplots(1, 4, figsize=(12.3, 2.55), gridspec_kw=dict(wspace=0.04, left=0.01, right=0.99, top=0.86, bottom=0.01))
show(ax[0], crop(f_item["rgb"], "nyu"), "RGB")
show(ax[1], gt, "Sensor depth", cmap="turbo", vmax=vmax)
show(ax[2], crop(f_pred, "nyu"), "DA3-Large depth", cmap="turbo", vmax=vmax)
show(ax[3], crop(overlay(f_item["rgb"], f_ours), "nyu"), "Obstacle map")
fig.savefig(f"{OUT}/failure_case.png", dpi=200)
plt.close(fig)

# ---- plain frames for the motivation slide
Image.fromarray(crop(n_item["rgb"], "nyu")).save(f"{OUT}/scene_indoor.png")
Image.fromarray(k_item["rgb"]).save(f"{OUT}/scene_outdoor.png")
print("Saved figures in", OUT)
