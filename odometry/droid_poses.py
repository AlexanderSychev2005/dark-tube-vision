"""DROID-SLAM (monocular, every frame, known intrinsics) camera poses.   python odometry/droid_poses.py --seqs trans_t1_a [--level dark]
Needs a DROID-SLAM checkout with built lietorch/droid_backends (--droid) and droid.pth. Writes <seq>/poses_droid[_level].npy (c2w, DROID scale)."""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/prepared/c3vd")
ap.add_argument("--seqs", nargs="+", required=True)
ap.add_argument("--droid", default="/shared-docker/DROID-SLAM")
ap.add_argument("--level", default="clean")
ap.add_argument("--enhance", action="store_true", help="auto-exposure + denoise after darkening (degrade.enhance)")
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feature_matching"))
import degrade  # noqa: E402
sys.path.insert(0, a.droid + "/droid_slam")
from droid import Droid  # noqa: E402

# demo.py defaults
ARGS = dict(weights=a.droid + "/droid.pth", buffer=4096, disable_vis=True, beta=0.3, filter_thresh=2.4, warmup=8, keyframe_thresh=4.0,
            frontend_thresh=16.0, frontend_window=25, frontend_radius=2, frontend_nms=1, backend_thresh=22.0, backend_radius=2, backend_nms=3,
            upsample=False, asynchronous=False, frontend_device="cuda", backend_device="cuda", stereo=False)


def stream(d, K, n, lvl):
    """demo.py image_stream: resize to ~384x512 area, crop to multiples of 8, scale intrinsics."""
    for t in range(n):
        im = degrade.level(cv2.imread(f"{d}/rgb/{t:04d}.png"), lvl, seed=t)  # BGR is fine: degrade and enhance are per-channel
        im = degrade.enhance(im) if a.enhance else im
        h0, w0 = im.shape[:2]
        h1, w1 = int(h0 * np.sqrt(384 * 512 / (h0 * w0))), int(w0 * np.sqrt(384 * 512 / (h0 * w0)))
        im = cv2.resize(im, (w1, h1))[: h1 - h1 % 8, : w1 - w1 % 8]
        k = torch.as_tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=torch.float32)
        k[0::2] *= w1 / w0
        k[1::2] *= h1 / h0
        yield t, torch.as_tensor(im).permute(2, 0, 1)[None], k


for seq in a.seqs:
    d = f"{a.root}/{seq}"
    K = np.array(json.load(open(d + "/camera.json"))["K"])
    n = len(os.listdir(d + "/rgb"))
    droid, t0 = None, time.time()
    torch.cuda.reset_peak_memory_stats()
    try:
        for t, im, k in stream(d, K, n, a.level):
            if droid is None:
                droid = Droid(SimpleNamespace(**ARGS, image_size=[im.shape[2], im.shape[3]]))
            droid.track(t, im, intrinsics=k)
        traj = droid.terminate(stream(d, K, n, a.level))  # (n, 7): t, q (xyzw), camera-to-world
    except Exception as e:  # count as a failed run, keep going with the other sequences
        print(seq, "FAILED", type(e).__name__, str(e)[:200], flush=True)
        del droid
        torch.cuda.empty_cache()
        continue
    tag = "droid" + ("" if a.level == "clean" else "_" + a.level) + ("_enh" if a.enhance else "")
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, 3], T[:, :3, :3] = traj[:, :3], Rotation.from_quat(traj[:, 3:]).as_matrix()
    np.save(f"{d}/poses_{tag}.npy", T)
    # key-frame depth (1/disparity, 1/8 resolution, same scale as the poses) as sparse depth for depth_prior.py
    v, (h0, w0) = droid.video, cv2.imread(f"{d}/rgb/0000.png").shape[:2]
    c = v.counter.value
    fr, disp = v.tstamp[:c].cpu().numpy().round().astype(int), v.disps[:c].cpu().numpy()
    hh, ww = disp.shape[1:]
    s = np.sqrt(384 * 512 / (h0 * w0))  # stream() resize factor; DROID pixel u at 1/8 is resized pixel 8u
    yy, xx = np.mgrid[:hh:2, :ww:2]
    xy = np.stack([xx.ravel() * 8 / s, yy.ravel() * 8 / s], 1)
    F, XY, Z = [], [], []
    for f, dd in zip(fr, disp):
        z = dd[::2, ::2].ravel()
        ok = z > 1e-3
        F.append(np.full(ok.sum(), f)), XY.append(xy[ok]), Z.append(1 / z[ok])
    np.savez(f"{d}/sparse_{tag}.npz", frame=np.concatenate(F), xy=np.concatenate(XY), z=np.concatenate(Z))
    print(seq, n, "frames", f"{n / (time.time() - t0):.1f} fps, peak GPU {round(torch.cuda.max_memory_allocated() / 2**30, 1)} GB", flush=True)
    del droid
    torch.cuda.empty_cache()
