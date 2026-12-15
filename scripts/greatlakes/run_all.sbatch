#!/bin/bash
# Full experiment: every DA3 model on every prepared dataset, then the obstacle evaluations,
# ablations, summary tables and figures.
#   sbatch scripts/greatlakes/run_all.sbatch
# Only some datasets:  sbatch --export=ALL,DATASETS=kitti scripts/greatlakes/run_all.sbatch
# Also runs as a plain script on any machine:  bash scripts/greatlakes/run_all.sbatch
# Predictions are cached, so a job that hits its time limit can simply be resubmitted.
#
#SBATCH --job-name=da3-eval
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu              # or spgpu (A40) if your account has access
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/logs/%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p outputs/logs
source .venv/bin/activate
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}   # weights were downloaded by setup.sh
nvidia-smi || true

MODELS="DA3-SMALL DA3-BASE DA3-LARGE DA3METRIC-LARGE"
if [ -z "${DATASETS:-}" ]; then          # default: every prepared dataset
  DATASETS=""
  [ -d data/nyu/test/rgb ] && DATASETS="$DATASETS nyu"
  [ -d data/kitti/test/rgb ] && DATASETS="$DATASETS kitti"
fi
echo "datasets:$DATASETS"

# 1) depth: GPU inference + metrics
for ds in $DATASETS; do
  for m in $MODELS; do
    python scripts/eval_depth.py --dataset $ds --model depth-anything/$m --align median
  done
  # the metric model also without any GT scale: the realistic setting
  python scripts/eval_depth.py --dataset $ds --model depth-anything/DA3METRIC-LARGE --align none
done

# 2) obstacles (CPU only; reuses the saved predictions). Runs in parallel per dataset.
for ds in $DATASETS; do
  (
    for m in $MODELS; do
      python scripts/eval_obstacles.py --dataset $ds --model $m --vis 5
    done
    python scripts/eval_obstacles.py --dataset $ds --model DA3METRIC-LARGE --align none --vis 5
    # baseline without ground removal (depth threshold only)
    for m in $MODELS; do
      python scripts/eval_obstacles.py --dataset $ds --model $m --strategy threshold --vis 0
    done
    # ablation: how the ground plane is chosen (on the largest model)
    python scripts/eval_obstacles.py --dataset $ds --model DA3-LARGE --strategy largest --vis 0
    python scripts/eval_obstacles.py --dataset $ds --model DA3-LARGE --no-gravity --vis 0
    python scripts/eval_obstacles.py --dataset $ds --model DA3-LARGE --strategy largest --no-gravity --vis 0
    # safety-distance sweep
    if [ $ds = nyu ]; then SWEEP="1 2 4 5"; else SWEEP="5 15 20"; fi
    for s in $SWEEP; do
      for m in $MODELS; do
        python scripts/eval_obstacles.py --dataset $ds --model $m --safety $s --vis 0
      done
    done
  ) > outputs/logs/obstacles_$ds.log 2>&1 &
done
wait

# 3) tables + figures
python scripts/summarize.py
for ds in $DATASETS; do python scripts/make_figures.py --dataset $ds --k 4; done
echo "All done: see outputs/results/summary.md and outputs/plots/"
