"""One pair format for every dataset: a JSON list of
  {"id", "ds", "img0", "img1", "H": 3x3}                         (planar, img0 -> img1)   or
  {"id", "ds", "img0", "img1", "K0", "K1", "R", "t"}             (relative pose img0 -> img1)
feature_matching/evaluate.py reads these, so adding a dataset = adding a builder here.
Usage: python feature_matching/make_pairs.py hpatches [--split i|v|all] | c3vd"""
import argparse
import glob
import json
import os

import numpy as np


def hpatches(root="data/raw/hpatches/hpatches-sequences-release", split="i"):
    out = []
    for s in sorted(glob.glob(os.path.join(root, "*" if split == "all" else split + "_*"))):
        for k in range(2, 7):
            out.append({"id": f"{os.path.basename(s)}_1_{k}", "ds": "hpatches-" + split, "img0": f"{s}/1.ppm", "img1": f"{s}/{k}.ppm",
                        "H": np.loadtxt(f"{s}/H_1_{k}").tolist()})
    return out


def c3vd(root="data/prepared/c3vd", gaps=(5, 10, 20), step=5):
    """Frame pairs (i, i+gap) of every prepared sequence; ground truth = relative pose from the registered camera poses."""
    out = []
    for seq in sorted(p.replace("\\", "/") for p in glob.glob(os.path.join(root, "*"))):  # forward slashes: manifests work on Linux too
        cam = json.load(open(seq + "/camera.json"))
        P = np.load(seq + "/poses.npy")
        for g in gaps:
            for i in range(0, len(P) - g, step):
                T = np.linalg.inv(P[i + g]) @ P[i]  # camera i -> camera i+g
                out.append({"id": f"{os.path.basename(seq)}_{i}_{i + g}", "ds": f"c3vd-gap{g}", "img0": f"{seq}/rgb/{i:04d}.png",
                            "img1": f"{seq}/rgb/{i + g:04d}.png", "K0": cam["K"], "K1": cam["K"], "R": T[:3, :3].tolist(), "t": T[:3, 3].tolist()})
    return out


def save(pairs, name):
    os.makedirs("feature_matching/pairs", exist_ok=True)
    p = f"feature_matching/pairs/{name}.json"
    json.dump(pairs, open(p, "w"))
    print(p, len(pairs), "pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["hpatches", "c3vd"])
    ap.add_argument("--split", default="i", choices=["i", "v", "all"])
    a = ap.parse_args()
    if a.what == "hpatches":
        save(hpatches(split=a.split), f"hpatches_{a.split}")
    else:
        pairs = c3vd()
        for g in sorted({p["ds"] for p in pairs}):  # one manifest per gap so AUC is reported per baseline
            save([p for p in pairs if p["ds"] == g], g.replace("-", "_"))
