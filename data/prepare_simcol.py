"""SimCol3D -> the prepared format of prepare_c3vd.py (no coverage mesh).   python data/prepare_simcol.py [scene ...]
Reads data/raw/simcol/SyntheticColon_{I,II,III}/{Frames_XX/{FrameBuffer,Depth}_NNNN.png, SavedPosition_XX.txt, SavedRotationQuaternion_XX.txt}
(https://doi.org/10.5522/04/24077763) and writes data/prepared/simcol/<XX>/{rgb, depth (uint16, 0.01 mm), poses.npy (c2w, mm), camera.json}.
Poses are Unity (left-handed): flipped as in misc/read_poses.py; the remaining camera-axis flip and unit scale are picked by depth reprojection."""
import glob
import itertools
import json
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SRC, DST = "data/raw/simcol", "data/prepared/simcol"
FX, C, W = 227.60416, 237.5, 475  # cam.txt
K = np.array([[FX, 0, C], [0, FX, C], [0, 0, 1.0]])
TM = np.diag([1.0, -1, 1, 1])


def raw_poses(scene, key):
    t = np.loadtxt(f"{SRC}/{scene}/SavedPosition_{key}.txt")
    q = np.loadtxt(f"{SRC}/{scene}/SavedRotationQuaternion_{key}.txt")
    P = np.tile(np.eye(4), (len(t), 1, 1))
    P[:, :3, :3], P[:, :3, 3] = Rotation.from_quat(q).as_matrix(), t
    return TM @ P @ TM


def depth_mm(path):
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * 200  # [0, 1] = [0, 20] cm


def consistency(P, d0, d1, i=0, j=10):
    """Share of frame-i depth points that land on frame j's depth within 1 mm."""
    v, u = np.nonzero(d0 > 0)
    X = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)]) * d0[v, u]
    Xj = (np.linalg.inv(P[j]) @ P[i] @ np.vstack([X, np.ones(X.shape[1])]))[:3]
    uv = np.round((K @ Xj)[:2] / Xj[2]).astype(int)
    ok = (Xj[2] > 0) & (uv[0] >= 0) & (uv[0] < W) & (uv[1] >= 0) & (uv[1] < W)
    dz = d1[uv[1][ok], uv[0][ok]]
    return float((np.abs(dz - Xj[2][ok]) < 1)[dz > 0].mean()) if ok.any() else 0.0


def calibrate(scene, key, frames):
    """Camera-axis flip F (c2w = P @ F) and unit scale (mm per pose unit) with the best depth reprojection."""
    P0 = raw_poses(scene, key)
    d0, d1 = (depth_mm(f"{frames}/Depth_{i:04d}.png") for i in (0, 10))
    best = (0, None, None)
    for sx, sy in itertools.product((1, -1), repeat=2):
        F = np.diag([sx, sy, sx * sy, 1.0])  # det +1
        for s in (1, 10, 100):
            P = P0 @ F
            P[:, :3, 3] *= s
            best = max(best, (consistency(P, d0, d1), F, s), key=lambda b: b[0])
    return best


def prepare(scene):
    F = s = None
    for frames in sorted(glob.glob(f"{SRC}/{scene}/Frames_*"), key=lambda p: int(p.split("_")[-1][1:])):
        key = os.path.basename(frames).split("_")[1]
        if F is None:
            score, F, s = calibrate(scene, key, frames)
            print(scene, "flip", np.diag(F)[:3], "mm/unit", s, "reprojection share", round(score, 3))
            assert score > 0.9, "pose convention not found"
        P = raw_poses(scene, key) @ F
        P[:, :3, 3] *= s
        out = f"{DST}/{key}"
        os.makedirs(out + "/rgb", exist_ok=True)
        os.makedirs(out + "/depth", exist_ok=True)
        n = len(P)
        for i in range(n):
            cv2.imwrite(f"{out}/rgb/{i:04d}.png", cv2.imread(f"{frames}/FrameBuffer_{i:04d}.png")[..., :3])
            cv2.imwrite(f"{out}/depth/{i:04d}.png", (depth_mm(f"{frames}/Depth_{i:04d}.png") * 100).astype(np.uint16))
        np.save(out + "/poses.npy", P)
        json.dump({"K": K.tolist(), "width": W, "height": W, "units": "mm"}, open(out + "/camera.json", "w"))
        print(key, n, "frames, path %.0f mm" % np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum(), flush=True)


if __name__ == "__main__":
    for sc in sys.argv[1:] or ["SyntheticColon_I", "SyntheticColon_II", "SyntheticColon_III"]:
        prepare(sc)
