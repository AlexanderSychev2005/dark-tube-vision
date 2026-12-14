"""README figures from evaluate.py output and the pose files.   python odometry/plot.py
Writes odometry/results/trajectories.png (top view of GT and estimated paths) and odometry/results/errors.png
(C3VD error vs light level, drift vs window length on SimCol3D and C3VDv2)."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feature_matching"))
from geometry import align_to

# fixed colour per method (validated categorical order); dashed = darkened frames
COL = {"droid": "#257de0", "xfeat-lg_ba": "#f47230", "vggt": "#00b894", "colmap": "#f2a600", "gt": "#222222", "static": "#9c9c9c"}
NAME = {"droid": "DROID-SLAM", "xfeat-lg_ba": "XFeat-LG VO + BA", "vggt": "VGGT", "colmap": "COLMAP", "static": "static camera"}
LEVELS = ["clean", "dim", "dark", "darker"]
LS = {"clean": "-", "dim": "-.", "dark": "--", "darker": (0, (1, 1.5))}  # line style per light level
OUT = "odometry/results"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})


def tracked(T):
    ok = np.isfinite(T).all((1, 2))
    ok[1:] &= ~(T[1:] == T[:-1]).all((1, 2))  # vo.py repeats the last pose when lost (see evaluate.py)
    return ok


def base_and_level(tag):
    b, lv = tag, "clean"
    for l in LEVELS[1:]:
        if f"_{l}" in tag:
            b, lv = tag.replace(f"_{l}", ""), l
    return b, lv


# ---- trajectories: top view in the plane of the two largest GT motion directions
panels = [("c3vd", "sigmoid_t1_a", "C3VD sigmoid_t1_a (53 mm)", ["droid", "droid_darker", "xfeat-lg_ba"]),
          ("simcol", "S1", "SimCol3D S1 (1.04 m)", ["droid", "droid_dark", "xfeat-lg_ba"]),
          ("c3vdv2", "c2_full_t1_v1", "C3VDv2 c2 (7.7 m)", ["droid"])]
fig, axs = plt.subplots(1, 3, figsize=(12, 4))
for ax, (ds, seq, title, tags) in zip(axs, panels):
    d = f"data/prepared/{ds}/{seq}"
    G = np.load(d + "/poses.npy")[:, :3, 3]
    c = G.mean(0)
    P = np.linalg.svd(G - c, full_matrices=False)[2][:2].T  # 3x2 projection
    g = (G - c) @ P
    ax.plot(g[:, 0], g[:, 1], color=COL["gt"], lw=2.4, label="ground truth", zorder=1)
    for t in tags:
        T = np.load(f"{d}/poses_{t}.npy")
        ok = tracked(T)
        if ok.mean() < 0.5:
            continue
        A = np.full((len(T), 3), np.nan)
        A[ok] = align_to(T[ok], np.load(d + "/poses.npy")[ok])[0][:, :3, 3]
        a = (A - c) @ P
        b, lv = base_and_level(t)
        ax.plot(a[:, 0], a[:, 1], color=COL[b], lw=1.6, ls=LS[lv], label=f"{NAME[b]}, {lv}", zorder=2)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("mm")
    ax.legend(loc="best", fontsize=8)
axs[0].set_ylabel("mm")
fig.suptitle("Camera path, top view (Sim(3)-aligned to ground truth)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/trajectories.png", dpi=150)

# ---- errors
rows = {ds: [json.loads(l) for l in open(f"{OUT}/poses_{ds}.jsonl")] for ds in ["c3vd", "simcol", "c3vdv2"]}
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
ax = axs[0]
for b in ["droid", "xfeat-lg_ba"]:
    med, n = [], []
    for lv in LEVELS:
        t = b if lv == "clean" else (f"{b}_{lv}" if b == "droid" else f"xfeat-lg_{lv}_ba")
        rs = [r for r in rows["c3vd"] if r["tag"] == t]
        ok = [r["ate_pct"] for r in rs if "ate_pct" in r]
        med.append(np.median(ok) if ok else np.nan)
        n.append(f"{len(ok)}/{len(rs)}")
    ax.plot(LEVELS, med, color=COL[b], lw=2, marker="o", ms=6, label=NAME[b])
    ax.annotate(f"{med[-1]:.1f} %", (3, med[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
st = np.median([r["ate_pct"] for r in rows["c3vd"] if r["tag"] == "static"])
ax.set_yscale("log")
ax.axhline(st, color=COL["static"], ls=":", lw=1.4)
ax.text(0, st * 0.82, f"static camera {st:.0f} %", color="#666666", fontsize=8, va="top")
ax.set_ylabel("median ATE, % of path (log)")
ax.set_title("C3VD: error vs light level", loc="left", fontsize=10)
ax.legend(loc="center right", fontsize=8)
for ax, ds, title in [(axs[1], "simcol", "SimCol3D: drift vs window length"), (axs[2], "c3vdv2", "C3VDv2: drift vs window length")]:
    keys = sorted({k for r in rows[ds] for k in r if k.startswith("drift_")}, key=lambda k: int(k[6:]))
    for t in ["static", "vggt", "xfeat-lg_ba", "droid_dim", "droid_dark", "droid"]:
        pts = []
        for k in keys:
            v = [r[k] for r in rows[ds] if r["tag"] == t and r.get(k)]
            if v:
                pts.append(np.mean(v, 0))
        if len(pts) < 2:
            continue
        pts = np.array(pts)
        b, lv = base_and_level(t)
        ls = ":" if t == "static" else LS[lv]
        ax.plot(pts[:, 1] / 1000, pts[:, 0], color=COL[b], ls=ls, lw=2 if t != "static" else 1.4, marker="o", ms=5,
                label=NAME[b] + ("" if lv == "clean" or t == "static" else f", {lv}"))
        if b == "droid":
            ax.annotate(lv, (pts[-1, 1] / 1000, pts[-1, 0]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color="#444444")
    ax.set_xlabel("window path length, m")
    ax.set_ylabel("ATE in window, mm")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/errors.png", dpi=150)
print("wrote", f"{OUT}/trajectories.png", f"{OUT}/errors.png")
