# DA3 depth for scene navigation

EECS 442 (Fall 2026) final project: Daniel Perkovic, Andy Tang, Sanjay Raman.

We evaluate **Depth Anything 3** (DA3, Lin et al. 2025) monocular depth across model sizes
(Small / Base / Large / Metric-Large) and environments (indoor **NYUv2**, outdoor **KITTI**).
We then use its depth maps in a downstream **obstacle and free-space detector**, to measure how
depth errors affect navigation.

## Pipeline

```
photo ──DA3──> depth map ──> 3D points ──RANSAC──> ground plane ──> height above ground
                                                                      │
                     free space (on the ground) / obstacle (sticks up, within safety distance)
```

* **Depth accuracy**: AbsRel, SqRel, RMSE, RMSE-log, δ1–δ3 against sensor ground truth.
  Relative-depth models are scale-aligned per image (median scaling). The metric model is
  also evaluated with no alignment.
* **Ground plane**: RANSAC over horizontal planes in the lower half of the image. It keeps the
  *lowest* well-supported one (tables and counters are horizontal too, but sit higher), with
  "up" taken from gravity (NYUv2 accelerometer; KITTI's level camera mounting).
* **Reference labels for scoring**:
  * NYUv2: GT depth plus a floor plane fit only on pixels *semantically labeled floor*. Images
    with too little visible floor are skipped.
  * KITTI: GT lidar depth plus a RANSAC road plane.
* **Obstacle / free-space scores**: precision (false alarms), recall (missed obstacles) and IoU,
  plus the angle and camera-height error of the predicted ground plane. Obstacles are scored
  within the safety distance (3 m indoors, 10 m outdoors); free space at any distance.

## Layout

| Path | What it does |
|---|---|
| `scripts/sanity_check.py` | run DA3 on one image, save a colorized depth map |
| `scripts/prepare_nyu.py` | NYUv2 `.mat` → `data/nyu/test/` (RGB, depth, floor masks, scene types, gravity) |
| `scripts/prepare_kitti.py` | KITTI raw + annotated depth → `data/kitti/test/` (same layout) |
| `scripts/eval_depth.py` | run a DA3 model on a dataset, cache predictions, compute depth metrics + runtime/memory |
| `scripts/eval_obstacles.py` | obstacle / free-space evaluation from cached predictions (CPU) |
| `scripts/summarize.py` | all results → `outputs/results/summary.md` + plots in `outputs/plots/` |
| `scripts/make_figures.py` | best / worst qualitative examples across models |
| `scripts/greatlakes/` | cluster setup and the full-experiment SLURM job |
| `src/datasets.py` | NYUv2 and KITTI loaders (shared item format) |
| `src/metrics.py` | depth metrics and scale alignment |
| `src/obstacles.py` | back-projection, ground-plane RANSAC, labeling, mask metrics |
| `src/da3.py` | turns saved DA3 outputs into GT-aligned depth (incl. metric-model focal scaling) |
| `src/analysis.py` | per-image texture score for the high- vs low-texture breakdown |

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/sanity_check.py data/test.jpg depth-anything/DA3-SMALL
```

## Data

**NYUv2** (~2.8 GB) → `data/nyu/`:
* `nyu_depth_v2_labeled.mat`: http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
* `splits.mat`: http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat

```bash
python scripts/prepare_nyu.py
```

**KITTI** (Eigen test split) → `data/kitti/`. Needs a free account at cvlibs.net.
* `data_depth_annotated.zip` from the KITTI depth benchmark (~14 GB) → unzip to `data/kitti/data_depth_annotated/`
* raw data (synced + rectified) and calibration for the 28 Eigen test drives → `data/kitti/raw/<date>/...`
* the Eigen test list, e.g. `splits/eigen/test_files.txt` from the monodepth2 repository → `data/kitti/eigen_test_files.txt`

```bash
python scripts/prepare_kitti.py
```

## Running

Quick local check (CPU is fine for a handful of images):
```bash
python scripts/eval_depth.py --dataset nyu --model depth-anything/DA3-SMALL --n 20
python scripts/eval_obstacles.py --dataset nyu --model DA3-SMALL --n 20 --vis 5
python scripts/summarize.py
```

Full experiment on Great Lakes:
```bash
bash scripts/greatlakes/setup.sh                 # once, on a login node
# edit --account in scripts/greatlakes/run_all.sbatch, then
sbatch scripts/greatlakes/run_all.sbatch         # ~1 h of GPU time, see outputs/logs/
```
Predictions are cached in `outputs/preds/`, so evaluations can be rerun on CPU without the model.

Useful flags for `eval_obstacles.py`: `--safety <m>` (sweep), `--strategy largest` and
`--no-gravity` (ground-plane ablations), `--align none` (metric model, no ground truth used).

## Known limitations

* When no floor is visible, the label-free detector calls the lowest visible surface (a desk,
  a counter) "free space". The NYUv2 reference skips such images, so this mostly shows up
  in qualitative figures.
* NYUv2 depth is in-painted Kinect depth; glass and windows have wrong GT (the sensor
  sees the pane while DA3 sees through it).
* Median alignment uses the ground truth's scale. Only `DA3METRIC-LARGE --align none`
  reflects a deployable system.

## AI use

Parts of this code were written with an AI assistant (Claude Code). The conversation
transcripts are kept with the submission, as the course policy requires.
