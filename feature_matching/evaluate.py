"""Evaluate matchers on pair manifests: one script for every dataset, method and degradation level.
  python feature_matching/evaluate.py --pairs feature_matching/pairs/hpatches_i.json feature_matching/pairs/c3vd_gap10.json --methods sift xfeat --levels clean dark
Each manifest is scored on its own with its own metric: "H" pairs -> homography corner error (MHA@px),
R,t pairs -> relative pose error (AUC@deg). Output dir: summary.jsonl, pairs.jsonl (per-pair errors), viz/ (match images)."""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import degrade
import geometry
import methods
import viz

LEVELS = {  # darker and noisier; gain scales brightness, shot = photons at full white, read = sensor noise
    "clean": {},
    "dim": dict(gain=0.5, shot=500, read=0.01, vignette=0.2),
    "dark": dict(gain=0.25, shot=200, read=0.015, vignette=0.4),
    "darker": dict(gain=0.12, shot=100, read=0.02, vignette=0.5),
}
ap = argparse.ArgumentParser()
ap.add_argument("--pairs", nargs="+", required=True)
ap.add_argument("--methods", nargs="+", default=methods.NAMES)
ap.add_argument("--levels", nargs="+", default=["clean"], choices=list(LEVELS))
ap.add_argument("--max-pairs", type=int, default=0, help="per manifest, evenly spaced, 0 = all")
ap.add_argument("--viz", type=int, default=3, help="match images saved per manifest, method and level")
ap.add_argument("--device", default="cuda")
ap.add_argument("--out-dir", default="feature_matching/results/benchmark")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
rd = lambda p, lv: degrade.degrade(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), **LEVELS[lv])


def error(pair, p0, p1, hw):
    """Pixels (homography pairs) or degrees (pose pairs); inf if the estimate fails."""
    if "H" in pair:
        h, w = hw
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        H = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, 3.0)[0] if len(p0) >= 4 else None
        gt = cv2.perspectiveTransform(c, np.array(pair["H"]))
        return np.inf if H is None else float(np.linalg.norm(cv2.perspectiveTransform(c, H) - gt, axis=-1).mean())
    est = geometry.estimate_pose(p0, p1, np.array(pair["K0"]), np.array(pair["K1"]))
    t = np.array(pair["t"])
    return float(geometry.pose_error(est, np.array(pair["R"]), t / np.linalg.norm(t)))


def load(m):
    ps = json.load(open(m))
    return ps[:: max(1, len(ps) // a.max_pairs)][: a.max_pairs] if a.max_pairs else ps  # evenly spaced, so every sequence is covered


manifests = {m: load(m) for m in a.pairs}
for name in a.methods:
    match = methods.get(name, a.device)
    first = next(iter(manifests.values()))[0]
    match(rd(first["img0"], "clean"), rd(first["img1"], "clean"))  # warm-up, excluded from timing
    for man, pairs in manifests.items():
        ds = pairs[0]["ds"]
        for lv in a.levels:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            errs, secs, nm, prec = [], [], [], []
            for k, pr in enumerate(pairs):
                im0, im1 = rd(pr["img0"], lv), rd(pr["img1"], lv)
                t0 = time.perf_counter()
                p0, p1 = match(im0, im1)
                secs.append(time.perf_counter() - t0)
                ok = viz.correct(pr, p0, p1)
                errs.append(error(pr, p0, p1, im0.shape[:2]))
                nm.append(len(p0))
                prec.append(float(ok.mean()) if len(ok) else 0.0)
                open(f"{a.out_dir}/pairs.jsonl", "a").write(json.dumps(
                    {"method": name, "ds": ds, "level": lv, "id": pr["id"], "err": errs[-1] if np.isfinite(errs[-1]) else None,
                     "matches": nm[-1], "precision": prec[-1], "sec": secs[-1]}) + "\n")
                if k < a.viz:
                    d = f"{a.out_dir}/viz/{ds}/{lv}/{name}"
                    os.makedirs(d, exist_ok=True)
                    img = viz.draw(im0, im1, p0, p1, ok, f"{name} | {lv} | {pr['id']} | err {errs[-1]:.2f} | prec {prec[-1]:.2f}")
                    cv2.imwrite(f"{d}/{pr['id']}.jpg", img[..., ::-1])
            errs = np.array(errs)
            pose = "R" in pairs[0]
            res = {"method": name, "ds": ds, "level": lv, "pairs": len(pairs), "matches": int(np.mean(nm)),
                   "precision": round(float(np.mean(prec)), 3), "sec_per_pair": round(float(np.mean(secs)), 4), "gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0,
                   **({f"AUC@{t}deg": round(v, 3) for t, v in zip((5, 10, 20), geometry.auc(errs))} if pose
                      else {f"MHA@{t}px": round(float((errs <= t).mean()), 3) for t in (1, 3, 5, 10)})}
            print(json.dumps(res), flush=True)
            open(f"{a.out_dir}/summary.jsonl", "a").write(json.dumps(res) + "\n")
