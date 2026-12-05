"""Run a DA3 model on a test set and report depth metrics.

Examples:
  python scripts/eval_depth.py --dataset nyu --model depth-anything/DA3-SMALL --n 20
  python scripts/eval_depth.py --dataset nyu --model depth-anything/DA3-LARGE              # all 654
  python scripts/eval_depth.py --dataset kitti --model depth-anything/DA3-LARGE
  python scripts/eval_depth.py --dataset nyu --model depth-anything/DA3METRIC-LARGE --align none

Saves:
  outputs/preds/<DATASET>/<MODEL>/<name>.npy        raw predictions (model resolution)
  outputs/preds/<DATASET>/<MODEL>/_timing.json      per-image runtime, peak GPU memory, GPU name
  outputs/results/depth_<DATASET>_<MODEL>_<ALIGN>.csv   per-image metrics, scene type, texture, runtime
Predictions are cached: rerunning skips inference for images already saved
(the timings recorded when they were made are kept).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.analysis import texture_score
from src.da3 import load_prediction
from src.datasets import DATASETS, get_dataset
from src.metrics import compute_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="nyu", choices=sorted(DATASETS))
ap.add_argument("--model", default="depth-anything/DA3-SMALL")
ap.add_argument("--n", type=int, default=None, help="only evaluate the first N images")
ap.add_argument("--align", default="median", choices=["median", "lstsq", "none"],
                help="'none' only makes sense for metric models (DA3METRIC-*, DA3NESTED-*)")
ap.add_argument("--root", default=None, help="override the dataset folder")
args = ap.parse_args()

tag = args.model.split("/")[-1]
pred_dir = f"outputs/preds/{args.dataset}/{tag}"
os.makedirs(pred_dir, exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)

ds = get_dataset(args.dataset, args.root)
n = len(ds) if args.n is None else min(args.n, len(ds))
device = "cuda" if torch.cuda.is_available() else "cpu"

timing_path = f"{pred_dir}/_timing.json"
timing = {"runtime_s": {}, "peak_mem_gb": None, "device": None}
if os.path.exists(timing_path):
    with open(timing_path) as f:
        timing = json.load(f)


def save_timing():
    with open(timing_path, "w") as f:
        json.dump(timing, f, indent=1)


model = None  # loaded lazily, only if some prediction isn't cached yet
rows = []
for i in range(n):
    item = ds[i]
    pred_path = f"{pred_dir}/{item['name']}.npy"

    if not os.path.exists(pred_path):
        if model is None:
            from depth_anything_3.api import DepthAnything3
            print(f"Loading {args.model} on {device}...")
            model = DepthAnything3.from_pretrained(args.model).to(device).eval()
            with torch.no_grad():                    # warm-up so runtime excludes CUDA init
                model.inference([item["rgb_path"]])
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            timing["device"] = torch.cuda.get_device_name() if device == "cuda" else "cpu"
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.inference([item["rgb_path"]])
        if device == "cuda":
            torch.cuda.synchronize()
        timing["runtime_s"][item["name"]] = time.perf_counter() - t0
        np.save(pred_path, np.asarray(out.depth)[0].astype(np.float32))
        if i % 25 == 0:
            save_timing()

    # resize to GT size (+ focal scaling for metric models)
    H, W = item["depth"].shape
    pred = load_prediction(pred_path, tag, item["K"], H, W)

    m = compute_metrics(pred, item["depth"], item["mask"], align=args.align,
                        min_depth=ds.MIN_DEPTH, max_depth=ds.MAX_DEPTH)
    runtime = timing["runtime_s"].get(item["name"], np.nan)
    m.update(name=item["name"], scene=item["scene"], texture=texture_score(item["rgb"], item["mask"]),
             runtime_s=runtime)
    rows.append(m)
    print(f"[{i + 1}/{n}] {item['name']}  abs_rel={m['abs_rel']:.3f}  delta1={m['delta1']:.3f}"
          f"  ({'cached' if np.isnan(runtime) else f'{runtime:.3f}s'})")

if device == "cuda" and model is not None:
    timing["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
save_timing()

df = pd.DataFrame(rows)
csv_path = f"outputs/results/depth_{args.dataset}_{tag}_{args.align}.csv"
df.to_csv(csv_path, index=False)

print(f"\n=== {tag} on {args.dataset} ({n} images, {args.align} alignment) ===")
for k in ["abs_rel", "sq_rel", "rmse", "rmse_log", "delta1", "delta2", "delta3"]:
    print(f"  {k:9s} {df[k].mean():.4f}")
if df["runtime_s"].notna().any():
    print(f"  runtime   {df['runtime_s'].median():.3f} s/image (median, on {timing['device']})")
if timing.get("peak_mem_gb"):
    print(f"  peak GPU memory: {timing['peak_mem_gb']:.2f} GB")
print("Saved", csv_path)
