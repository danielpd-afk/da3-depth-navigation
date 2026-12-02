"""Run a DA3 model on NYUv2 test images and report depth metrics.

Examples:
  python scripts/eval_nyu.py --model depth-anything/DA3-SMALL --n 20
  python scripts/eval_nyu.py --model depth-anything/DA3-LARGE          # all 654

Saves:
  outputs/preds/nyu/<MODEL>/<name>.npy   raw predictions (model resolution)
  outputs/results/nyu_<MODEL>.csv        per-image metrics + runtime
Predictions are cached: rerunning skips inference for images already saved.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.datasets import NYUv2Test
from src.metrics import compute_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="depth-anything/DA3-SMALL")
ap.add_argument("--n", type=int, default=None, help="only evaluate the first N images")
ap.add_argument("--align", default="median", choices=["median", "lstsq"])
ap.add_argument("--root", default="data/nyu/test")
args = ap.parse_args()

tag = args.model.split("/")[-1]
pred_dir = f"outputs/preds/nyu/{tag}"
os.makedirs(pred_dir, exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)

ds = NYUv2Test(args.root)
n = len(ds) if args.n is None else min(args.n, len(ds))
device = "cuda" if torch.cuda.is_available() else "cpu"

model = None  # loaded lazily, only if some prediction isn't cached yet
rows = []
for i in range(n):
    item = ds[i]
    pred_path = f"{pred_dir}/{item['name']}.npy"
    runtime = np.nan

    if os.path.exists(pred_path):
        pred = np.load(pred_path)
    else:
        if model is None:
            from depth_anything_3.api import DepthAnything3
            print(f"Loading {args.model} on {device}...")
            model = DepthAnything3.from_pretrained(args.model).to(device).eval()
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = model.inference([item["rgb_path"]])
        if device == "cuda":
            torch.cuda.synchronize()
        runtime = time.time() - t0
        pred = np.asarray(out.depth)[0].astype(np.float32)
        np.save(pred_path, pred)

    # predictions come out at the model's working resolution -> resize to GT size
    H, W = item["depth"].shape
    pred_full = cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR)

    m = compute_metrics(pred_full, item["depth"], item["mask"], align=args.align,
                        min_depth=ds.MIN_DEPTH, max_depth=ds.MAX_DEPTH)
    m.update(name=item["name"], runtime_s=runtime)
    rows.append(m)
    t_str = "cached" if np.isnan(runtime) else f"{runtime:.2f}s"
    print(f"[{i + 1}/{n}] {item['name']}  abs_rel={m['abs_rel']:.3f}  "
          f"delta1={m['delta1']:.3f}  ({t_str})")

df = pd.DataFrame(rows)
csv_path = f"outputs/results/nyu_{tag}_{args.align}.csv"
df.to_csv(csv_path, index=False)

print(f"\n=== {tag} on NYUv2 ({n} images, {args.align} alignment, {device}) ===")
for k in ["abs_rel", "sq_rel", "rmse", "rmse_log", "delta1", "delta2", "delta3"]:
    print(f"  {k:9s} {df[k].mean():.4f}")
if df["runtime_s"].notna().any():
    print(f"  runtime   {df['runtime_s'].mean():.3f} s/image (first image includes warm-up)")
if device == "cuda":
    print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
print("Saved", csv_path)