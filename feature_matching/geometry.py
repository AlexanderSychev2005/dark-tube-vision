"""Relative pose from matches, pose error and AUC. Run `python feature_matching/geometry.py` for the self-check."""
import cv2
import numpy as np


def estimate_pose(p0, p1, K0, K1, thr=1.0):
    """Essential matrix + RANSAC. thr in pixels. Returns (R, t_unit, n_inliers) or None."""
    if len(p0) < 5:
        return None
    n0 = (p0 - K0[[0, 1], [2, 2]]) / K0[[0, 1], [0, 1]]
    n1 = (p1 - K1[[0, 1], [2, 2]]) / K1[[0, 1], [0, 1]]
    f = np.mean([K0[0, 0], K0[1, 1], K1[0, 0], K1[1, 1]])
    try:
        E, mask = cv2.findEssentialMat(n0, n1, np.eye(3), method=cv2.RANSAC, prob=0.99999, threshold=thr / f)
        if E is None:
            return None
        n, R, t, _ = cv2.recoverPose(E[:3], n0, n1, np.eye(3), mask=mask)
    except cv2.error:  # degenerate input (e.g. almost collinear matches): count as a failed pair
        return None
    return R, t.ravel(), n


def pose_error(est, R_gt, t_gt):
    """Degrees: max(rotation error, translation-direction error). Scale is unobservable from two views."""
    if est is None:
        return np.inf
    R, t, _ = est
    e_r = np.degrees(np.arccos(np.clip((np.trace(R_gt.T @ R) - 1) / 2, -1, 1)))
    c = abs(t @ t_gt) / (np.linalg.norm(t) * np.linalg.norm(t_gt) + 1e-12)
    return max(e_r, np.degrees(np.arccos(np.clip(c, -1, 1))))


def auc(errors, thresholds=(5, 10, 20)):
    """Area under the cumulative error curve up to each threshold, normalised to [0, 1]."""
    e = np.r_[0, np.sort(errors)]
    rec = np.r_[0, np.arange(1, len(e)) / (len(e) - 1)]
    trap = getattr(np, "trapezoid", None) or np.trapz
    out = []
    for t in thresholds:
        i = np.searchsorted(e, t)
        out.append(trap(np.r_[rec[:i], rec[i - 1]], np.r_[e[:i], t]) / t)
    return out


def align_to(T, G):
    """Similarity-align estimated c2w poses T (arbitrary scale) to reference poses G. Rotation from all orientations
    (a straight path leaves the roll about it unobservable from positions alone), then scale and shift from positions."""
    U, _, Vt = np.linalg.svd(sum(g[:3, :3] @ t[:3, :3].T for t, g in zip(T, G)))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    c, g = T[:, :3, 3] - T[:, :3, 3].mean(0), G[:, :3, 3] - G[:, :3, 3].mean(0)
    s = (g * (c @ R.T)).sum() / (c**2).sum()
    out = np.array(T, dtype=np.float64)
    out[:, :3, :3] = R @ T[:, :3, :3]
    out[:, :3, 3] = s * T[:, :3, 3] @ R.T + G[:, :3, 3].mean(0) - s * R @ T[:, :3, 3].mean(0)
    return out, s


if __name__ == "__main__":
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]])
    R_gt = cv2.Rodrigues(np.array([0.05, -0.1, 0.02]))[0]
    t_gt = np.array([1.5, 0.2, 0.3])
    proj = lambda P: (P @ K.T)[:, :2] / (P @ K.T)[:, 2:]
    errs = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        X = rng.uniform([-1, -1, 4], [1, 1, 8], (300, 3))
        p0, p1 = proj(X), proj(X @ R_gt.T + t_gt) + rng.normal(0, 0.3, (300, 2))
        bad = rng.choice(300, 60, replace=False)  # 20% outliers
        p1[bad] = rng.uniform(0, 600, (60, 2))
        errs.append(pose_error(estimate_pose(p0, p1, K, K), R_gt, t_gt / np.linalg.norm(t_gt)))
    assert np.median(errs) < 2.0, errs
    assert pose_error(None, R_gt, t_gt) == np.inf
    assert np.allclose(auc(np.zeros(10)), 1) and np.allclose(auc(np.full(10, np.inf)), 0)
    Tt = np.tile(np.eye(4), (20, 1, 1))
    Tt[:, :3, 3] = np.c_[np.linspace(0, 3, 20), np.zeros(20), np.zeros(20)]
    Gt = Tt.copy()
    Gt[:, :3, :3], Gt[:, :3, 3] = R_gt, 2.5 * Tt[:, :3, 3] @ R_gt.T + 1  # straight path, rotated + scaled
    Ta, sc = align_to(Tt, Gt)
    assert np.allclose(Ta, Gt, atol=1e-6) and abs(sc - 2.5) < 1e-6
    print("ok, median pose error %.2f deg, auc=%s" % (np.median(errs), np.round(auc(errs), 3)))
