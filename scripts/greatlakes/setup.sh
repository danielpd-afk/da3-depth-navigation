#!/bin/bash
# One-time setup on a Great Lakes LOGIN node (has internet; compute nodes may not).
#   cd ~/da3-depth-navigation && bash scripts/greatlakes/setup.sh
set -euo pipefail

module load python/3.12 2>/dev/null || module load python   # check `module avail python` if this fails

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Download all model weights now, so the GPU job never waits on the network.
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["DA3-SMALL", "DA3-BASE", "DA3-LARGE", "DA3METRIC-LARGE"]:
    print("downloading", m)
    snapshot_download(f"depth-anything/{m}")
PY
echo "Setup done. Next: copy data/ over (see README), then: sbatch scripts/greatlakes/run_all.sbatch"
