"""Bundle adjustment over key frames: each key frame is matched to the next `gaps` key frames, anchor pixels of a key frame are followed
through those pairs (tracks()), each anchor is a 3D point; poses + points minimise the Cauchy-robust reprojection error (Ceres via pycolmap).
Non-key frames follow the rigid correction of their reference key frame.   python odometry/ba.py  (self-check)"""
import numpy as np
from scipy.spatial.transform import Rotation


def triangulate_depth(K, Ta, Tb, xa, xb):
    """Depth along the rays of frame a for matches xa <-> xb (c2w poses); nan where the point is behind a camera or reprojects > 2 px off."""
    import cv2

    inv = np.linalg.inv
    Pa, Pb = K @ inv(Ta)[:3], K @ inv(Tb)[:3]
    X = cv2.triangulatePoints(Pa, Pb, xa.T.astype(np.float64), xb.T.astype(np.float64))
    X = (X[:3] / X[3]).T
    h = np.c_[X, np.ones(len(X))].T
    za, zb = (inv(Ta)[:3] @ h)[2], (inv(Tb)[:3] @ h)[2]
    pr = (Pb @ h)[:2] / (Pb @ h)[2]
    ok = (za > 0) & (zb > 0) & (np.linalg.norm(pr.T - xb, axis=1) < 2) & np.isfinite(X).all(1)
    return np.where(ok, za, np.nan)


def tracks(pairs, n_anchor=400, radius=8.0):
    """Multi-view points from pairwise matches. Anchors of key frame ka are matched pixels of pair (ka, ka+1); in every pair (ka, kb)
    an anchor's position is interpolated from that pair's matches (smooth flow on a tube wall), kept if a match lies within `radius` px.
    Points seen in two views only leave the scale between pairs free when the camera moves straight; shared anchors tie it."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree

    by_a = {}
    for ka, kb, xa, xb in pairs:
        by_a.setdefault(ka, []).append((kb, xa, xb))
    anchors, obs, n0 = [], [], 0
    for ka in sorted(by_a):
        lst = by_a[ka]
        lst.sort(key=lambda x: x[0])
        xa0 = lst[0][1]
        anc = xa0[np.random.default_rng(ka).choice(len(xa0), min(n_anchor, len(xa0)), replace=False)]
        for kb, xa, xb in lst:
            if len(xa) < 4:
                continue
            q = LinearNDInterpolator(xa, xb)(anc)
            near = cKDTree(xa).query(anc)[0] < radius
            m = near & np.isfinite(q).all(1)
            obs.append((n0 + np.nonzero(m)[0], ka, kb, q[m]))
        anchors.append(anc)
        n0 += len(anc)
    return anchors, obs


def _cfw(img):
    c = img.cam_from_world
    c = c() if callable(c) else c
    M = np.eye(4)
    M[:3] = c.matrix()
    return M


def adjust(T, kfs, K, pairs, W=800, H=640):
    """T (N,4,4) c2w; kfs key-frame indices (ascending); pairs: list of (ka, kb, xa, xb) with ka < kb positions in kfs.
    Ceres BA through pycolmap (COLMAP gauge: first camera fixed, scale fixed by the second). Returns (new T, per-key-frame depth ratio, report)."""
    import tempfile

    import pycolmap

    Tk = T[kfs]
    nk = len(kfs)
    anchors, ob = tracks(pairs)
    ka_of = np.concatenate([np.full(len(x), k) for k, x in zip(sorted({p[0] for p in pairs}), anchors)])
    ua = np.concatenate(anchors).astype(np.float64)
    z0 = np.full(len(ua), np.nan)
    for pt, ka, kb, q in ob:  # initial depth: triangulated in the anchor's first pair
        sel = np.isnan(z0[pt])
        if sel.any():
            z0[pt[sel]] = triangulate_depth(K, Tk[ka], Tk[kb], ua[pt[sel]], q[sel])
    keep = np.isfinite(z0) & (z0 > 0)
    ray = np.c_[(ua[:, 0] - K[0, 2]) / K[0, 0], (ua[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(ua))] * np.nan_to_num(z0)[:, None]
    Xw = np.einsum("nij,nj->ni", Tk[ka_of, :3, :3], ray) + Tk[ka_of, :3, 3]
    # observations per key frame: (point id, xy)
    obs = {k: [] for k in range(nk)}
    for i in np.nonzero(keep)[0]:
        obs[ka_of[i]].append((i, ua[i]))
    for pt, ka, kb, q in ob:
        for i, xy in zip(pt, q):
            if keep[i]:
                obs[kb].append((i, xy))
    tracks_ = {i: [] for i in np.nonzero(keep)[0]}
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/cameras.txt", "w") as f:
            f.write(f"1 PINHOLE {W} {H} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}\n")
        with open(d + "/images.txt", "w") as f:
            for k in range(nk):
                M = np.linalg.inv(Tk[k])
                qx, qy, qz, qw = Rotation.from_matrix(M[:3, :3]).as_quat()
                f.write(f"{k + 1} {qw} {qx} {qy} {qz} {M[0, 3]} {M[1, 3]} {M[2, 3]} 1 kf{k:05d}\n")
                f.write(" ".join(f"{xy[0]} {xy[1]} {i + 1}" for i, xy in obs[k]) + "\n")
                for j, (i, _) in enumerate(obs[k]):
                    tracks_[i].append(f"{k + 1} {j}")
        with open(d + "/points3D.txt", "w") as f:
            for i, tr in tracks_.items():
                f.write(f"{i + 1} {Xw[i, 0]} {Xw[i, 1]} {Xw[i, 2]} 128 128 128 0 " + " ".join(tr) + "\n")
        rec = pycolmap.Reconstruction(d)
    med_err = lambda: (rec.update_point_3d_errors(), float(np.median([p.error for p in rec.points3D.values()])))[1]
    before = med_err()
    opt = pycolmap.BundleAdjustmentOptions()
    opt.refine_focal_length = opt.refine_principal_point = opt.refine_extra_params = False
    opt.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    opt.ceres.loss_function_scale = 1.0
    opt.ceres.solver_options.max_num_iterations = 500
    opt.print_summary = False
    pycolmap.bundle_adjustment(rec, opt)
    after = med_err()
    Tn = np.stack([np.linalg.inv(_cfw(rec.image(k + 1))) for k in range(nk)])
    ratio = np.ones(nk)
    for k in range(nk):
        ids = [i for i, _ in obs[k] if ka_of[i] == k]
        if ids:
            z1 = [(_cfw(rec.image(k + 1)) @ np.r_[rec.point3D(i + 1).xyz, 1])[2] for i in ids]
            ratio[k] = np.median(np.array(z1) / z0[ids])
    out = T.copy()
    ref = np.searchsorted(kfs, np.arange(len(T)), side="right") - 1  # latest key frame at or before each frame
    for j in range(len(T)):
        k = max(ref[j], 0)
        out[j] = Tn[k] @ np.linalg.inv(Tk[k]) @ T[j]
    rep = dict(points=int(keep.sum()), views_mean=float(np.mean([len(t) for t in tracks_.values()])), reproj_px_before=before, reproj_px_after=after)
    return out, ratio, rep


def _synth(seed=0, n=12, pts=4000, noise_t=0.1, noise_r=0.01):
    """Camera flying along the axis of a tube of radius 5; returns GT poses, noisy poses, K, matches between frames up to 3 apart."""
    rng = np.random.default_rng(seed)
    K = np.array([[400, 0, 400], [0, 400, 320], [0, 0, 1.0]])
    G = np.tile(np.eye(4), (n, 1, 1))
    G[:, 2, 3] = np.arange(n) * 2.0  # camera flies along z through a tube of radius 5
    th, zz = rng.uniform(0, 2 * np.pi, pts), rng.uniform(0, 2 * n + 20, pts)
    W = np.c_[5 * np.cos(th), 5 * np.sin(th), zz]

    def see(T):
        Xc = (W - T[:3, 3]) @ T[:3, :3]
        u = Xc[:, :2] / Xc[:, 2:] * 400 + [400, 320]
        ok = (Xc[:, 2] > 1) & (u[:, 0] >= 0) & (u[:, 0] < 800) & (u[:, 1] >= 0) & (u[:, 1] < 640)
        return u, ok

    noisy = G.copy()
    for i in range(2, n):
        noisy[i, :3, :3] = Rotation.from_rotvec(rng.normal(0, noise_r, 3)).as_matrix()
        noisy[i, :3, 3] += rng.normal(0, noise_t, 3)
    pairs = []
    for a in range(n):
        for b in range(a + 1, min(a + 4, n)):
            (ua, oa), (ub, ob) = see(G[a]), see(G[b])
            m = oa & ob
            pairs.append((a, b, ua[m] + rng.normal(0, 0.3, (m.sum(), 2)), ub[m] + rng.normal(0, 0.3, (m.sum(), 2))))
    return G, noisy, K, pairs


if __name__ == "__main__":  # noisy poses must get closer to the truth
    G, noisy, K, pairs = _synth()
    T1, _, rep = adjust(noisy, np.arange(len(G)), K, pairs)
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feature_matching"))
    from geometry import align_to

    err = lambda T: np.linalg.norm(align_to(T, G)[0][:, :3, 3] - G[:, :3, 3], axis=1).mean()
    print(f"position error {err(noisy):.3f} -> {err(T1):.3f}", rep)
    assert err(T1) < 0.3 * err(noisy)
