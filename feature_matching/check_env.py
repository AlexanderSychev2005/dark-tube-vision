"""Smoke test for a new machine: python feature_matching/check_env.py [--device cuda]
Loads every method and matches one synthetic image pair, so missing packages or weights show up before the long runs."""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import methods

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
try:
    import torch

    print("torch", torch.__version__, "| gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "| hip:", torch.version.hip)
except ImportError:
    print("torch not installed")
rng = np.random.default_rng(0)
img = cv2.GaussianBlur(rng.random((480, 640, 3)).astype(np.float32), (0, 0), 2)
img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
img2 = cv2.warpPerspective(img, np.array([[1, 0.02, 15], [0, 1, 10], [0, 0, 1.0]]), (640, 480))
for name in methods.NAMES:
    try:
        t = time.time()
        f = methods.get(name, a.device)
        load = time.time() - t
        p0, p1 = f(img, img2)
        shift = np.median(np.abs((p1 - p0) - [15, 10])) if len(p0) else float("nan")
        print(f"ok     {name:14s} load {load:5.1f}s  matches {len(p0):5d}  median shift error {shift:.2f}px")
    except Exception as e:
        print(f"FAILED {name:14s} {type(e).__name__}: {str(e).splitlines()[0][:110] if str(e) else ''}")
