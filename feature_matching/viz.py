import cv2
import numpy as np


def correct(pair, p0, p1, thr=3.0):
    """Per-match correctness from the ground truth (pixels): homography reprojection error, or
    symmetric epipolar distance for pose pairs (a match sliding along its epipolar line still counts as correct)."""
    if len(p0) == 0:
        return np.zeros(0, bool)
    if "H" in pair:
        q = cv2.perspectiveTransform(p0.reshape(-1, 1, 2).astype(np.float64), np.array(pair["H"])).reshape(-1, 2)
        return np.linalg.norm(q - p1, axis=1) < thr
    K0, K1, R, t = (np.array(pair[k]) for k in ("K0", "K1", "R", "t"))
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K1).T @ tx @ R @ np.linalg.inv(K0)
    x0, x1 = np.c_[p0, np.ones(len(p0))], np.c_[p1, np.ones(len(p1))]
    l1, l0 = x0 @ F.T, x1 @ F  # epipolar lines in image 1 / image 0
    d = lambda l, x: np.abs((l * x).sum(1)) / np.maximum(np.hypot(l[:, 0], l[:, 1]), 1e-12)
    return np.maximum(d(l1, x1), d(l0, x0)) < thr


def draw(im0, im1, p0, p1, ok, title="", max_lines=150):
    """Side by side, green = correct match, red = wrong. Returns RGB uint8."""
    h = max(im0.shape[0], im1.shape[0])
    c = np.zeros((h, im0.shape[1] + im1.shape[1], 3), np.uint8)
    c[: im0.shape[0], : im0.shape[1]], c[: im1.shape[0], im0.shape[1] :] = im0, im1
    for i in np.random.default_rng(0).permutation(len(p0))[:max_lines]:
        a = tuple(int(x) for x in p0[i])
        b = (int(p1[i][0]) + im0.shape[1], int(p1[i][1]))
        cv2.line(c, a, b, (0, 200, 0) if ok[i] else (230, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(c, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return c
