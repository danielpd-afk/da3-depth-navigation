#!/bin/bash
# One-time setup on a Great Lakes LOGIN node (has internet; compute nodes may not).
#   cd ~/da3-depth-navigation && bash scripts/greatlakes/setup.sh
set -euo pipefail

module load python/3.12   # check `module avail python` if this fails

[ -x .venv/bin/python ] || python -m venv .venv   # reuse an existing environment
source .venv/bin/activate
pip install --upgrade pip

# PyTorch built for CUDA 12.6: the default (CUDA 13) builds no longer run on the V100s of the
# `gpu` partition ("no kernel image is available for execution on the device").
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126

# Our own dependencies (everything in requirements.txt except DA3 itself)
grep -v "depth-anything-3" requirements.txt > /tmp/reqs_$USER.txt
pip install -r /tmp/reqs_$USER.txt

# DA3 lists open3d as a dependency, but only its benchmarking code (which we don't use)
# imports it, and open3d has no build for Great Lakes' system libraries (glibc 2.28).
# So install DA3 without its dependency list, then its dependencies minus open3d.
pip install --no-deps "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
pip install einops e3nn huggingface-hub imageio "moviepy==1.0.3" "numpy<2" omegaconf opencv-python \
    pillow pillow-heif plyfile requests safetensors trimesh typer
# optional extras: inference works without them, so a failed install here is only a warning
for pkg in xformers evo pycolmap; do
    pip install "$pkg" || echo "WARNING: could not install $pkg (not needed for depth inference)"
done

# Check that DA3 imports, then download all model weights now, so the GPU job never waits on the network.
python - <<'PY'
from depth_anything_3.api import DepthAnything3  # noqa: F401  (fails loudly if something is missing)
from huggingface_hub import snapshot_download
for m in ["DA3-SMALL", "DA3-BASE", "DA3-LARGE", "DA3METRIC-LARGE"]:
    print("downloading", m)
    snapshot_download(f"depth-anything/{m}")
print("DA3 import OK, weights downloaded")
PY
echo "Setup done. Next: mkdir -p outputs/logs, then: sbatch scripts/greatlakes/run_all.sbatch"
