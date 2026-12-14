"""Pose tag `gtsparse`: ground-truth poses plus sparse ground-truth depth, the best case for depth_prior.py.
Separates the depth-prior error from the pose error.   python gaussian_splatting/gt_sparse.py --seqs trans_t1_a
Writes <seq>/poses_gtsparse.npy (= poses.npy) and sparse_gtsparse.npz: GT depth on a 16 px grid in every 4th frame,
about as dense as DROID-SLAM key-frame depth (odometry/droid_poses.py)."""
import argparse
import shutil

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/prepared/c3vd")
ap.add_argument("--seqs", nargs="+", required=True)
a = ap.parse_args()
for seq in a.seqs:
    d = f"{a.root}/{seq}"
    shutil.copy(d + "/poses.npy", d + "/poses_gtsparse.npy")
    F, XY, Z = [], [], []
    for i in range(0, len(np.load(d + "/poses.npy")), 4):
        z = cv2.imread(f"{d}/depth/{i:04d}.png", cv2.IMREAD_UNCHANGED)[8::16, 8::16].astype(np.float64) / 100  # 0.01 mm -> mm
        yy, xx = np.mgrid[8:8 + 16 * z.shape[0]:16, 8:8 + 16 * z.shape[1]:16]
        ok = z > 0
        F.append(np.full(ok.sum(), i)), XY.append(np.c_[xx[ok], yy[ok]]), Z.append(z[ok])
    np.savez(d + "/sparse_gtsparse.npz", frame=np.concatenate(F), xy=np.concatenate(XY).astype(np.float64), z=np.concatenate(Z))
    print(seq, "sparse points", sum(map(len, Z)), flush=True)
