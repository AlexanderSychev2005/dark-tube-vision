"""ATE / rotation error of every poses_<tag>.npy against GT poses.npy, Sim(3)-aligned on the frames the method tracked.
  python odometry/evaluate.py [--root data/prepared/c3vd] [--tags droid colmap vggt] [--windows 300 1000]   -> table + odometry/results/poses.jsonl
Not tracked: NaN, or the previous pose repeated exactly (vo.py holds the last pose when it loses track).
Below MIN_TRACKED of the frames a run counts as failed: an ATE over a few frames says nothing.
--windows: drift vs length, mean ATE (mm) over non-overlapping windows of that many frames, each Sim(3)-aligned on its own."""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feature_matching"))
from geometry import align_to

MIN_TRACKED = 0.5
STRIDED = {"vggt"}  # gets every k-th frame by design (vggt_poses.py --max-frames): no MIN_TRACKED


def score(T, G, min_tracked=MIN_TRACKED):
    ok = np.isfinite(T).all((1, 2))
    ok[1:] &= ~(T[1:] == T[:-1]).all((1, 2))
    if ok.mean() < min_tracked or ok.sum() < 3:
        return dict(tracked=float(ok.mean()))
    A, s = align_to(T[ok], G[ok])
    e = np.linalg.norm(A[:, :3, 3] - G[ok, :3, 3], axis=1)
    re = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", A[:, :3, :3], G[ok, :3, :3]) - 1) / 2, -1, 1)))
    path = np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1).sum()
    return dict(tracked=round(float(ok.mean()), 3), ate_mm=round(float(np.sqrt((e**2).mean())), 3), ate_pct=round(float(100 * np.sqrt((e**2).mean()) / path), 2),
                rot_med_deg=round(float(np.median(re)), 2), path_mm=round(float(path), 1))


def static(G):
    """Reference: a camera that never moves, placed at the mean position. A method at or above this tracks nothing."""
    path = np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1).sum()
    e = np.linalg.norm(G[:, :3, 3] - G[:, :3, 3].mean(0), axis=1)
    return dict(tracked=1.0, ate_mm=round(float(np.sqrt((e**2).mean())), 3), ate_pct=round(float(100 * np.sqrt((e**2).mean()) / path), 2), path_mm=round(float(path), 1))


def drift(T, G, L, min_tracked=0.9):
    out = []
    for i in range(0, len(G) - L + 1, L):
        r = static(G[i:i + L]) if T is None else score(T[i:i + L], G[i:i + L], min_tracked)
        if "ate_mm" in r:
            out.append((r["ate_mm"], r["path_mm"]))
    return [round(float(v), 1) for v in np.mean(out, 0)] if out else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/prepared/c3vd")
    ap.add_argument("--tags", nargs="*", help="default: every poses_<tag>.npy found")
    ap.add_argument("--windows", nargs="*", type=int, default=[])
    ap.add_argument("--out", default="odometry/results/poses.jsonl")
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(f"{a.root}/*/")):
        seq = os.path.basename(d.rstrip("/\\"))
        G = np.load(d + "poses.npy")
        rows.append(dict(seq=seq, tag="static", **static(G), **{f"drift_{L}": drift(None, G, L) for L in a.windows}))
        for f in sorted(glob.glob(d + "poses_*.npy")):
            tag = os.path.basename(f)[6:-4]
            if a.tags and tag not in a.tags:
                continue
            T = np.load(f)
            m = 0 if tag in STRIDED else MIN_TRACKED
            rows.append(dict(seq=seq, tag=tag, **score(T, G, m), **{f"drift_{L}": drift(T, G, L, 0 if m == 0 else 0.9) for L in a.windows}))
    seqs = sorted({r["seq"] for r in rows if r["tag"] != "static"})
    rows = [r for r in rows if r["seq"] in seqs]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    tags = ["static"] + sorted({r["tag"] for r in rows} - {"static"})
    print(f"ATE % of path (tracked share; fail = under {MIN_TRACKED:.0%} tracked)\n| seq | " + " | ".join(tags) + " |\n|---|" + "---|" * len(tags))
    for s in seqs:
        cell = lambda t: next((f"{r['ate_pct']} ({r['tracked']:.2f})" if "ate_pct" in r else f"fail ({r['tracked']:.2f})" for r in rows if r["seq"] == s and r["tag"] == t), "-")
        print(f"| {s} | " + " | ".join(cell(t) for t in tags) + " |")
    mean = lambda t: np.mean([r["ate_pct"] for r in rows if r["tag"] == t and "ate_pct" in r] or [np.nan])
    print("| mean | " + " | ".join(f"{mean(t):.2f}" for t in tags) + " |")
    if a.windows:
        print("\ndrift: mean ATE mm (mean window path mm) in windows of L frames\n| tag | " + " | ".join(map(str, a.windows)) + " |\n|---|" + "---|" * len(a.windows))
        for t in tags:
            v = lambda L: [r[f"drift_{L}"] for r in rows if r["tag"] == t and r.get(f"drift_{L}") is not None]
            print(f"| {t} | " + " | ".join("{:.1f} ({:.0f})".format(*np.mean(v(L), 0)) if v(L) else "-" for L in a.windows) + " |")
