"""Dense depth prior without GT: Depth-Anything gives relative inverse depth, an affine fit to the sparse VO depth of each frame (odometry/vo.py) sets its scale.
  python gaussian_splatting/depth_prior.py --seqs trans_t1_a --method roma [--model depth-anything/Depth-Anything-V2-Base-hf]
Writes data/prepared/c3vd/<seq>/depth_prior_<method>.npy (N, H, W) float16 in the VO scale; prints its error vs GT depth (GT only used for this score)."""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feature_matching"))
import degrade
from geometry import align_to

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/prepared/c3vd")
ap.add_argument("--seqs", nargs="+", required=True)
ap.add_argument("--method", default="roma", help="pose tag from odometry/vo.py or odometry/*_poses.py, e.g. roma, roma_dark_ba")
ap.add_argument("--level", default="clean", choices=list(degrade.LEVELS), help="darken frames before the depth network")
ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Base-hf")
a = ap.parse_args()
pipe = pipeline("depth-estimation", model=a.model, device=0)


def fit(p, q):
    """q ~ s*p + t, robust: refit on the points within 2.5 MAD."""
    keep = np.ones(len(p), bool)
    for _ in range(4):
        s, t = np.linalg.lstsq(np.c_[p[keep], np.ones(keep.sum())], q[keep], rcond=None)[0]
        r = np.abs(s * p + t - q)
        keep = r < 2.5 * 1.48 * np.median(r[keep]) + 1e-9
    return s, t


for seq in a.seqs:
    d = f"{a.root}/{seq}"
    z = np.load(f"{d}/sparse_{a.method}.npz")
    n = len(os.listdir(d + "/rgb"))
    out, prev = [], None
    for i in range(n):
        m = z["frame"] == i
        img = Image.fromarray(degrade.level(np.array(Image.open(f"{d}/rgb/{i:04d}.png").convert("RGB")), a.level, seed=i))
        dp = pipe(img)["predicted_depth"].float()
        p = dp.reshape(1, 1, *dp.shape[-2:])
        p = torch.nn.functional.interpolate(p, size=img.size[::-1], mode="bilinear")[0, 0].numpy()
        xy, zz = z["xy"][m].round().astype(int), z["z"][m]
        med = np.median(zz[zz > 0]) if (zz > 0).any() else 1.0
        # the 0.1-10x median window drops near-parallel triangulation outliers
        ok = (zz > 0.1 * med) & (zz < 10 * med) & (xy[:, 0] >= 0) & (xy[:, 0] < p.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < p.shape[0])
        st = fit(p[xy[ok, 1], xy[ok, 0]], 1 / zz[ok]) if ok.sum() > 30 else prev
        s, t = st if st is not None and st[0] > 0 else prev if prev is not None else (1.0, 1.0)
        prev = (s, t)
        zmin, zmax = np.percentile(zz[ok], [1, 99]) if ok.sum() else (0.1, 10)
        out.append((1 / np.clip(s * p + t, 1 / (5 * zmax), 1 / (0.2 * zmin))).astype(np.float16))
    out = np.stack(out)
    np.save(f"{d}/depth_prior_{a.method}.npy", out)
    G = np.load(d + "/poses.npy")
    sc = align_to(np.load(f"{d}/poses_{a.method}.npy"), G)[1]
    e = []
    for i in range(0, n, max(1, n // 40)):
        g = cv2.imread(f"{d}/depth/{i:04d}.png", -1).astype(np.float32) / 100
        v = g > 0
        e.append((np.abs(out[i].astype(np.float32)[v] * sc - g[v]).mean(), (np.abs(out[i].astype(np.float32)[v] * sc - g[v]) / g[v]).mean()))
    print(f"{seq} prior vs GT depth: {np.mean([x[0] for x in e]):.2f} mm mean abs, AbsRel {np.mean([x[1] for x in e]):.3f}", flush=True)
