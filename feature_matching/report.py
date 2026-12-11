"""Tables and plots from a run directory. python feature_matching/report.py feature_matching/results/benchmark
Writes report.md (one table per dataset and level) and plots/: metric vs darkness level, pose-error CDF, speed vs accuracy."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "feature_matching/results/benchmark"
rows = [json.loads(l) for l in open(f"{d}/summary.jsonl")]
pairs = [json.loads(l) for l in open(f"{d}/pairs.jsonl")]
os.makedirs(f"{d}/plots", exist_ok=True)
KEY = lambda r: "AUC@10deg" if "AUC@10deg" in r else "MHA@3px"  # headline metric per dataset kind
order = lambda xs: sorted(set(xs), key=list(dict.fromkeys(xs)).index)  # keep first-seen order
dss, lvs, mts = order([r["ds"] for r in rows]), order([r["level"] for r in rows]), order([r["method"] for r in rows])

md = []
for ds in dss:
    for lv in lvs:
        rs = [r for r in rows if r["ds"] == ds and r["level"] == lv]
        if not rs:
            continue
        cols = [c for c in rs[0] if c.startswith(("AUC", "MHA"))] + ["precision", "matches", "sec_per_pair", "gpu_mb"]
        md += [f"### {ds} / {lv}  ({rs[0]['pairs']} pairs)", "", "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        md += ["| " + r["method"] + " | " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rs] + [""]
open(f"{d}/report.md", "w").write("\n".join(md))

for ds in dss:  # headline metric vs darkness
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for m in mts:
        pts = [(lv, r[KEY(r)]) for lv in lvs for r in rows if r["ds"] == ds and r["level"] == lv and r["method"] == m]
        if pts:
            ax.plot(*zip(*pts), marker="o", label=m)
    ax.set(title=ds, xlabel="darkness level", ylabel=KEY([r for r in rows if r["ds"] == ds][0]), ylim=(0, 1.02))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{d}/plots/{ds}_vs_level.png", dpi=140)
    plt.close(fig)

for ds in dss:  # error CDF per method (clean level)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for m in mts:
        e = [p["err"] if p["err"] is not None else np.inf for p in pairs if p["ds"] == ds and p["method"] == m and p["level"] == lvs[0]]
        if e:
            e = np.sort(e)
            ax.step(np.r_[0, e[np.isfinite(e)]], np.r_[0, np.arange(1, np.isfinite(e).sum() + 1)] / len(e), where="post", label=m)
    ax.set(title=f"{ds} / {lvs[0]}: error CDF", xlabel="error (deg or px)", ylabel="share of pairs", xlim=(0, 20), ylim=(0, 1.02))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{d}/plots/{ds}_cdf.png", dpi=140)
    plt.close(fig)

sp = "c3vd-gap10" if "c3vd-gap10" in dss else dss[0]  # one dataset: the headline metrics of different datasets are not comparable
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for m in mts:
    for r in rows:
        if r["method"] == m and r["level"] == lvs[0] and r["ds"] == sp:
            ax.scatter(r["sec_per_pair"] * 1000, r[KEY(r)])
            ax.annotate(m, (r["sec_per_pair"] * 1000, r[KEY(r)]), fontsize=7)
ax.set(xscale="log", xlabel="ms per pair (this machine)", ylabel=KEY(rows[0]), title=f"speed vs accuracy, {sp}")
fig.tight_layout()
fig.savefig(f"{d}/plots/speed_vs_accuracy.png", dpi=140)
print("wrote", f"{d}/report.md", "and", f"{d}/plots/")
