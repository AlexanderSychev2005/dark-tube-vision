"""Fly-through video of a trained scene along the recorded camera path.
  python gaussian_splatting/render_video.py gaussian_splatting/results/dark/droid_dark/sigmoid_t1_a_prior_cam_dark [dark]   (level of the shown frames)
Left: real frame, middle: render, right: rendered depth. A green 'held out' mark = the model never saw that frame."""
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train

d = sys.argv[1].rstrip("/")
ck = torch.load(d + "/scene.pt")
train.a.poses = ck.get("poses", "gt")
train.a.level = sys.argv[2] if len(sys.argv) > 2 else "clean"
D = train.load(ck["seq"])
H, W = D["rgb"].shape[1:3]
params = {k: ck[k].to("cuda") for k in ("means", "scales", "quats", "opacities", "colors")}
beta = ck["beta"].to("cuda")
vw = cv2.VideoWriter(d + "/flythrough.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15, (W * 3, H))
with torch.no_grad():
    for i in range(D["n"]):
        rgb, dep, _ = train.render(params, D["c2w"][i], D["K"], W, H, ck["light"], beta, ck["r0"])
        dm = (dep.clamp(0, 8) / 8 * 255).byte().cpu().numpy()
        depth = cv2.applyColorMap(dm, cv2.COLORMAP_TURBO)
        pred = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
        held = 8 <= i % 24 < 16
        frame = np.concatenate([D["rgb"][i][..., ::-1], pred, depth], 1).copy()
        cv2.putText(frame, "held out" if held else "train", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0) if held else (200, 200, 200), 2)
        vw.write(frame)
vw.release()
print("wrote", d + "/flythrough.mp4")
