"""COLMAP (pycolmap) incremental SfM with the known pinhole intrinsics, sequential matching.   python odometry/colmap_poses.py --seqs trans_t1_a
Largest model is kept; frames it did not register are NaN. Writes <seq>/poses_colmap.npy (c2w, COLMAP scale). Work dir: /tmp/colmap/<seq>."""
import argparse
import json
import os
import shutil
import time

import numpy as np
import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/prepared/c3vd")
ap.add_argument("--seqs", nargs="+", required=True)
ap.add_argument("--overlap", type=int, default=15, help="each frame is matched to this many following frames")
ap.add_argument("--work", default="/tmp/colmap")
a = ap.parse_args()

for seq in a.seqs:
    d = os.path.abspath(f"{a.root}/{seq}")
    w = f"{a.work}/{seq}"
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    K = np.array(json.load(open(d + "/camera.json"))["K"])
    n = len(os.listdir(d + "/rgb"))
    t0 = time.time()
    db = w + "/db.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}"
    pycolmap.extract_features(db, d + "/rgb", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader, device=pycolmap.Device.cpu)
    pair = pycolmap.SequentialPairingOptions()
    pair.overlap = a.overlap
    pycolmap.match_sequential(db, pairing_options=pair, device=pycolmap.Device.cpu)
    opt = pycolmap.IncrementalPipelineOptions()
    opt.ba_refine_focal_length = opt.ba_refine_principal_point = opt.ba_refine_extra_params = False
    maps = pycolmap.incremental_mapping(db, d + "/rgb", w, options=opt)
    T = np.full((n, 4, 4), np.nan)
    if maps:
        rec = max(maps.values(), key=lambda r: r.num_reg_images())
        for img in rec.images.values():
            if not img.has_pose:
                continue
            M = np.eye(4)
            M[:3] = img.cam_from_world().matrix()
            T[int(os.path.splitext(img.name)[0])] = np.linalg.inv(M)
    np.save(f"{d}/poses_colmap.npy", T)
    print(seq, "models", len(maps), "registered", int(np.isfinite(T).all((1, 2)).sum()), "of", n, f"{time.time() - t0:.0f} s", flush=True)
