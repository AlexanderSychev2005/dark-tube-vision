"""C3VDv2 screening videos (full colon, EM-tracker poses, no depth) -> prepared pinhole format.   python data/prepare_c3vdv2.py c1_full_t1_v1 [--stride 2]
Reads data/raw/c3vdv2/<video>.zip {rgb/N.png, pose_<video>.txt} straight from the zip; same camera and pose convention as C3VD v1 (prepare_c3vd.py).
Writes data/prepared/c3vdv2/<video>/{rgb/NNNN.png, poses.npy (c2w, mm), camera.json}; every --stride-th frame, renumbered from 0."""
import argparse
import json
import os
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from prepare_c3vd import K, VH, VW, maps

ap = argparse.ArgumentParser()
ap.add_argument("videos", nargs="+")
ap.add_argument("--stride", type=int, default=2)
a = ap.parse_args()
mu, mv = maps()
for v in a.videos:
    z = zipfile.ZipFile(f"data/raw/c3vdv2/{v}.zip")
    frames = {int(os.path.splitext(os.path.basename(n))[0]): n for n in z.namelist() if n.startswith("rgb/") and n.endswith(".png")}
    poses = np.loadtxt(z.open(f"pose_{v}.txt"), delimiter=",").reshape(-1, 4, 4).transpose(0, 2, 1)
    ids = [i for i in sorted(frames) if i < len(poses)][:: a.stride]
    out = f"data/prepared/c3vdv2/{v}"
    os.makedirs(out + "/rgb", exist_ok=True)
    for k, i in enumerate(ids):
        im = cv2.imdecode(np.frombuffer(z.read(frames[i]), np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(f"{out}/rgb/{k:04d}.png", cv2.remap(im, mu, mv, cv2.INTER_LINEAR))
    P = poses[ids]
    np.save(out + "/poses.npy", P)
    json.dump({"K": K.tolist(), "width": VW, "height": VH, "units": "mm", "source_frames": ids}, open(out + "/camera.json", "w"))
    print(v, len(ids), "frames, path %.0f mm" % np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum(), flush=True)
