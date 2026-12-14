"""VGGT (feed-forward, all frames at once) camera poses.   python odometry/vggt_poses.py --seqs trans_t1_a [--max-frames 300]
Every `stride`-th frame so at most --max-frames go in one pass; the rest are NaN. Writes <seq>/poses_vggt.npy (c2w, VGGT scale)."""
import argparse
import os

import numpy as np
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/prepared/c3vd")
ap.add_argument("--seqs", nargs="+", required=True)
ap.add_argument("--max-frames", type=int, default=300)
a = ap.parse_args()
model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()

import time  # noqa: E402

for seq in a.seqs:
    t0 = time.time()
    d = f"{a.root}/{seq}"
    n = len(os.listdir(d + "/rgb"))
    ids = np.arange(0, n, int(np.ceil(n / a.max_frames)))
    imgs = load_and_preprocess_images([f"{d}/rgb/{i:04d}.png" for i in ids]).to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(imgs)
    w2c, _ = pose_encoding_to_extri_intri(pred["pose_enc"], imgs.shape[-2:])
    w2c = w2c[0].float().cpu().numpy()
    T = np.full((n, 4, 4), np.nan)
    for k, i in enumerate(ids):
        M = np.eye(4)
        M[:3] = w2c[k]
        T[i] = np.linalg.inv(M)
    np.save(f"{d}/poses_vggt.npy", T)
    print(seq, "frames", len(ids), "of", n, "fps", round(n / (time.time() - t0), 1), "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
