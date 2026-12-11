"""Camera poses from the video alone (no GT poses, no GT depth): key-frame visual odometry.
Matches -> two-view start -> triangulate key-frame depth -> PnP for every following frame.
  python gaussian_splatting/estimate_poses.py --seqs trans_t1_a sigmoid_t1_a --method roma
Writes data/prepared/c3vd/<seq>/poses_<method>.npy (c2w, arbitrary scale) and, if poses.npy (GT) exists, prints ATE (mm) and rotation error after Sim(3) alignment."""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feature_matching"))
import methods
from geometry import align_to

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/prepared/c3vd")
ap.add_argument("--seqs", nargs="+", required=True)
ap.add_argument("--method", default="roma", choices=methods.NAMES)
ap.add_argument("--flow", type=float, default=10, help="median pixel motion that makes a frame a new key frame")
a = ap.parse_args()
match = methods.get(a.method, "cuda")


def inv(T):
    return np.linalg.inv(T)


def triangulate(K, Ta, Tb, xa, xb):
    """Points seen in both frames -> (pixels in a, depth in a, pixels in b, depth in b). T are c2w."""
    Pa, Pb = K @ inv(Ta)[:3], K @ inv(Tb)[:3]
    X = cv2.triangulatePoints(Pa, Pb, xa.T.astype(np.float64), xb.T.astype(np.float64))
    X = (X[:3] / X[3]).T
    h = np.c_[X, np.ones(len(X))].T
    za, zb = (inv(Ta)[:3] @ h)[2], (inv(Tb)[:3] @ h)[2]
    pr = (Pb @ h)[:2] / (Pb @ h)[2]
    ok = (za > 0) & (zb > 0) & (np.linalg.norm(pr.T - xb, axis=1) < 2) & np.isfinite(X).all(1)
    return xa[ok], za[ok], xb[ok], zb[ok]


def track(K, ref, xr, xj):
    """Pose of the new frame from matches to a key frame with known sparse depth.
    Returns (c2w, pixels, depth) of the PnP inliers in the new frame, or None; the sparse depth later anchors a monocular depth prior."""
    d = ref["depth"](xr[:, 0], xr[:, 1])
    ok = np.isfinite(d)
    if ok.sum() < 20:
        return None
    ray = np.c_[(xr[ok, 0] - K[0, 2]) / K[0, 0], (xr[ok, 1] - K[1, 2]) / K[1, 1], np.ones(ok.sum())]
    X = (ray * d[ok, None]).astype(np.float64)
    good, rv, tv, inl = cv2.solvePnPRansac(X, xj[ok].astype(np.float64), K, None, reprojectionError=2.0, iterationsCount=300)
    if not good or inl is None or len(inl) < 20:
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rv)[0], tv[:, 0]
    i = inl[:, 0]
    return ref["T"] @ inv(T), xj[ok][i], X[i] @ T[2, :3] + T[2, 3]


def keyframe(T, px, z):
    return dict(T=T, depth=LinearNDInterpolator(px, z, fill_value=np.nan))


for seq in a.seqs:
    d = f"{a.root}/{seq}"
    K = np.array(json.load(open(d + "/camera.json"))["K"], np.float64)
    n = len(os.listdir(d + "/rgb"))
    img = lambda i: cv2.imread(f"{d}/rgb/{i:04d}.png")[..., ::-1].copy()
    T, S = [np.eye(4) for _ in range(n)], {}  # S[frame] = (pixels, depth) samples in the arbitrary VO scale
    I0, flow = img(0), lambda p, q: float(np.median(np.linalg.norm(p - q, axis=1)))
    b = 1
    while b < n - 1:  # two-view start: first frame with enough motion
        x0, xb = match(I0, img(b))
        if len(x0) > 30 and flow(x0, xb) >= a.flow:
            break
        b += 1
    E, m = cv2.findEssentialMat(x0, xb, K, cv2.RANSAC, 0.999, 1.0)
    _, R, t, _ = cv2.recoverPose(E, x0, xb, K, mask=m)
    Tr = np.eye(4)
    Tr[:3, :3], Tr[:3, 3] = R, t[:, 0]
    T[b] = inv(Tr)
    pa, za, pb, zb = triangulate(K, T[0], T[b], x0, xb)
    k0, S[0] = keyframe(T[0], pa, za), (pa, za)
    for j in range(1, b):  # frames before the start pair are tracked against frame 0
        p, q = match(I0, img(j))
        r = track(K, k0, p, q) if len(p) else None
        T[j] = T[j - 1] if r is None else r[0]
        if r is not None:
            S[j] = r[1:]
    ref, fail, Iref = keyframe(T[b], pb, zb), 0, img(b)
    for j in range(b + 1, n):
        Ij = img(j)
        p, q = match(Iref, Ij)
        r = track(K, ref, p, q) if len(p) else None
        Tj = T[j - 1] if r is None else r[0]
        fail += r is None
        if r is not None:
            S[j] = r[1:]
        T[j] = Tj
        if Tj is not T[j - 1] and len(p) > 30 and flow(p, q) >= a.flow:
            ref, Iref = keyframe(Tj, *triangulate(K, ref["T"], Tj, p, q)[2:]), Ij
    T = np.stack(T)
    np.save(f"{d}/poses_{a.method}.npy", T)
    fr = [i for i in S for _ in S[i][1]]
    np.savez(f"{d}/sparse_{a.method}.npz", frame=fr, xy=np.concatenate([S[i][0] for i in S]), z=np.concatenate([S[i][1] for i in S]))
    msg = f"{seq} frames {n} start {b} lost {fail}"
    if os.path.exists(d + "/poses.npy"):
        G = np.load(d + "/poses.npy")
        A, s = align_to(T, G)
        e = np.linalg.norm(A[:, :3, 3] - G[:, :3, 3], axis=1)
        re = [np.degrees(np.arccos(np.clip((np.trace(A[i, :3, :3].T @ G[i, :3, :3]) - 1) / 2, -1, 1))) for i in range(n)]
        msg += f" | ATE rmse {np.sqrt((e**2).mean()):.2f} mm (path {np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1).sum():.0f} mm), rot err median {np.median(re):.2f} max {np.max(re):.2f} deg, scale {s:.2f}"
    print(msg, flush=True)
