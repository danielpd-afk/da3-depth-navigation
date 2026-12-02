import sys, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from depth_anything_3.api import DepthAnything3

img = sys.argv[1] if len(sys.argv) > 1 else "data/test.jpg"
model_name = sys.argv[2] if len(sys.argv) > 2 else "depth-anything/DA3-SMALL"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading {model_name} on {device}...")
model = DepthAnything3.from_pretrained(model_name).to(device).eval()

t0 = time.time()
with torch.no_grad():
    pred = model.inference([img])
print(f"Inference: {time.time() - t0:.2f} s")

depth = np.asarray(pred.depth)[0]
print("Depth shape:", depth.shape, "| min/max:", depth.min(), depth.max())

out = f"outputs/test_depth_{model_name.split('/')[-1]}.png"
plt.imsave(out, depth, cmap="turbo")
print("Saved", out)
