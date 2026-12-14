"""Mean metrics over sequences for every run configuration found under a results folder.
  python gaussian_splatting/report.py [gaussian_splatting/results]
Writes <results>/summary/report.md and summary.png."""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "gaussian_splatting/results"
runs = {}
for f in sorted(glob.glob(root + "/**/summary.jsonl", recursive=True)):
    for l in open(f):
        r = json.loads(l)
        p = r.get("poses", "gt")
        runs[(r["seq"], p, r.get("depth", "gt" if p == "gt" else "none"), r["init"], r["light"], r.get("level", "clean"))] = r
cfgs = sorted({k[1:] for k in runs}, key=lambda c: (c[0] != "gt", c))
KEYS = ["psnr", "ssim", "lpips", "depth_err_mm", "mesh_dist_mm", "gaussians"]
name = lambda c: f"poses {c[0]}, depth {c[1]}, init {c[2]}, {'light' if c[3] else 'no light'}, {c[4]}"
rows = {c: [r for q, r in runs.items() if q[1:] == c] for c in cfgs}
mean = {c: {k: np.mean([r[k] for r in rs]) for k in KEYS} for c, rs in rows.items()}
os.makedirs(root + "/summary", exist_ok=True)
md = ["| run | sequences | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 2)]
md += [f"| {name(c)} | {len(rows[c])} | " + " | ".join(f"{m[k]:.3g}" for k in KEYS) + " |" for c, m in mean.items()]
open(root + "/summary/report.md", "w").write("\n".join(md))
fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
for a, k, t in zip(ax, ["psnr", "depth_err_mm", "mesh_dist_mm"], ["PSNR, dB (higher better)", "depth error, mm", "distance to GT mesh, mm"]):
    a.barh(range(len(cfgs)), [mean[c][k] for c in cfgs])
    a.set_yticks(range(len(cfgs)), [name(c) for c in cfgs] if k == "psnr" else [])
    a.set_title(t, fontsize=9)
    a.invert_yaxis()
    a.tick_params(labelsize=7)
ax[0].set_xlim(22, None)
plt.tight_layout()
plt.savefig(root + "/summary/summary.png", dpi=130)
print("\n".join(md))
