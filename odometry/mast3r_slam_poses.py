"""MASt3R-SLAM (calibrated, every frame) key-frame poses.   python odometry/mast3r_slam_poses.py --seqs trans_t1_a
Runs the checkout's main.py (--repo) without viewer; only key frames get a pose, other frames are NaN. Writes <seq>/poses_mast3r-slam.npy (c2w)."""
import argparse
import glob
import json
import os
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/prepared/c3vd")
ap.add_argument("--seqs", nargs="+", required=True)
ap.add_argument("--repo", default="/shared-docker/MASt3R-SLAM")
a = ap.parse_args()

for seq in a.seqs:
    d = os.path.abspath(f"{a.root}/{seq}")
    cam = json.load(open(d + "/camera.json"))
    K = np.array(cam["K"])
    n = len(os.listdir(d + "/rgb"))
    cfg, intr = f"/tmp/m3s_{seq}.yaml", f"/tmp/m3s_{seq}_intr.yaml"
    open(cfg, "w").write('inherit: "config/base.yaml"\nuse_calib: True\ndataset:\n  subsample: 1\n')
    open(intr, "w").write(f"width: {cam['width']}\nheight: {cam['height']}\ncalibration: [{K[0, 0]}, {K[1, 1]}, {K[0, 2]}, {K[1, 2]}]\n")
    # pip-installed mast3r lacks mast3r.utils; use the bundled checkout
    # official Naver checkpoints are full pickles, which torch>=2.6 refuses by default
    env = dict(os.environ, PYTHONPATH=f"{a.repo}/thirdparty/mast3r:{a.repo}/thirdparty/mast3r/dust3r:{a.repo}", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    t0 = time.time()
    subprocess.run(["python3", "main.py", "--dataset", d + "/rgb", "--config", cfg, "--calib", intr, "--no-viz", "--save-as", f"ev_{seq}"], cwd=a.repo, env=env, check=True)
    f = sorted(glob.glob(f"{a.repo}/logs/ev_{seq}/**/*.txt", recursive=True), key=os.path.getmtime)[-1]
    T = np.full((n, 4, 4), np.nan)
    for ts, x, y, z, qx, qy, qz, qw in np.loadtxt(f, ndmin=2):
        i = int(round(ts * 30))  # RGBFiles timestamps are frame / 30
        T[i] = np.eye(4)
        T[i, :3, :3], T[i, :3, 3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), (x, y, z)
    np.save(f"{d}/poses_mast3r-slam.npy", T)
    print(seq, "key frames", int(np.isfinite(T).all((1, 2)).sum()), "of", n, f"{n / (time.time() - t0):.1f} fps (incl. model load)", flush=True)
