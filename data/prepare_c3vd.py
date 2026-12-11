"""C3VD -> pinhole format used everywhere else.   python data/prepare_c3vd.py [seq ...]
Reads data/raw/c3vd/<seq>/{NNNN_color.png, NNNN_depth.tiff, pose.txt} (omnidirectional camera) and writes
data/prepared/c3vd/<seq>/{rgb/NNNN.png, depth/NNNN.png (uint16, 0.01 mm, 0 = no surface), coverage_mesh.obj, poses.npy (N,4,4 camera->world, mm, z forward), camera.json}.
Conventions verified on trans_t1_a: pose.txt is column-major, camera is x right / y down / z forward, depth is along z;
reprojecting GT depth between frames agrees to 0.02 mm median (run with --check)."""
import argparse
import glob
import json
import os
import shutil
import time
import zipfile

import cv2
import numpy as np

# C3VD calibration (cfhq190l_omnidirectional_values.txt): Scaramuzza model, z(rho) = a0 + a2 rho^2 + a3 rho^3 + a4 rho^4
W, H, CX, CY = 1350, 1080, 679.544839263292, 543.975887548343
A0, A2, A3, A4 = 769.243600037458, -0.000812770624150226, 6.25674244578925e-07, -1.19662182144280e-09
AFF = np.array([[0.999986882249990, 0.00288273829525059], [-0.00296316513429569, 1.0]])
VW, VH, VF = 800, 640, 400.0  # virtual pinhole: 90 deg horizontal field of view
K = np.array([[VF, 0, VW / 2], [0, VF, VH / 2], [0, 0, 1.0]])


def _z(rho):
    return A0 + A2 * rho**2 + A3 * rho**3 + A4 * rho**4


def maps():
    """Fisheye pixel (u, v) for every pixel of the virtual pinhole image."""
    v, u = np.mgrid[:VH, :VW]
    x, y = (u - K[0, 2]) / VF, (v - K[1, 2]) / VF
    rho_grid = np.linspace(0, 700, 7001)
    rho = np.interp(np.hypot(x, y), rho_grid / _z(rho_grid), rho_grid)  # tan(theta) = rho / z(rho)
    n = np.maximum(np.hypot(x, y), 1e-12)
    p = np.stack([x / n * rho, y / n * rho], -1) @ AFF.T
    return (p[..., 0] + CX).astype(np.float32), (p[..., 1] + CY).astype(np.float32)


def read(path, flags=cv2.IMREAD_COLOR):
    """imread that retries: freshly extracted files can be locked for a moment (antivirus scan on Windows)."""
    for _ in range(10):
        img = cv2.imread(path, flags)
        if img is not None:
            return img
        time.sleep(1)
    raise FileNotFoundError(path)


def prepare(seq, src="data/raw/c3vd", dst="data/prepared/c3vd"):
    mu, mv = maps()
    if not os.path.isdir(f"{src}/{seq}") and os.path.exists(f"{src}/{seq}.zip"):  # zip as downloaded
        zipfile.ZipFile(f"{src}/{seq}.zip").extractall(src)
    out = os.path.join(dst, seq)
    os.makedirs(out + "/rgb", exist_ok=True)
    os.makedirs(out + "/depth", exist_ok=True)
    # some archives name frames 0_color.png, others 0000_color.png: key everything by the integer frame index
    frames = sorted(glob.glob(f"{src}/{seq}/*_color.png"), key=lambda f: int(os.path.basename(f).split("_")[0]))
    for f in frames:
        n = int(os.path.basename(f).split("_")[0])
        i = f"{n:04d}"
        cv2.imwrite(f"{out}/rgb/{i}.png", cv2.remap(read(f), mu, mv, cv2.INTER_LINEAR))
        d = read(next(q for q in (f"{src}/{seq}/{i}_depth.tiff", f"{src}/{seq}/{n}_depth.tiff") if os.path.exists(q)), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * 100  # mm
        d = cv2.remap(d, mu, mv, cv2.INTER_NEAREST)
        cv2.imwrite(f"{out}/depth/{i}.png", np.where(d < 99.9, d * 100, 0).astype(np.uint16))
    poses = np.loadtxt(f"{src}/{seq}/pose.txt", delimiter=",").reshape(-1, 4, 4).transpose(0, 2, 1)
    np.save(out + "/poses.npy", poses[: len(frames)])
    shutil.copy(f"{src}/{seq}/coverage_mesh.obj", out)  # GT surface of the segment (for 3D error later)
    json.dump({"K": K.tolist(), "width": VW, "height": VH, "units": "mm"}, open(out + "/camera.json", "w"))
    return out


def check(out, i=0, j=6):
    """Share of GT depth points of frame i that land on frame j's depth within 1 mm after reprojection through the poses."""
    rd = lambda k: cv2.imread(f"{out}/depth/{k:04d}.png", cv2.IMREAD_UNCHANGED) / 100.0
    P = np.load(out + "/poses.npy")
    di, dj = rd(i), rd(j)
    v, u = np.nonzero(di)
    Xi = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)]) * di[v, u]
    Xj = (np.linalg.inv(P[j]) @ P[i] @ np.vstack([Xi, np.ones(Xi.shape[1])]))[:3]
    uv = (K @ Xj)[:2] / Xj[2]
    uu, vv = np.round(uv).astype(int)
    ok = (Xj[2] > 0) & (uu >= 0) & (uu < VW) & (vv >= 0) & (vv < VH)
    dz = dj[vv[ok], uu[ok]]
    ok2 = dz > 0
    err = np.abs(dz[ok2] - Xj[2][ok][ok2])
    return float(np.median(err)), float((err < 1).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seqs", nargs="*")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for s in a.seqs or sorted({os.path.basename(p)[:-4] if p.endswith(".zip") else os.path.basename(p) for p in glob.glob("data/raw/c3vd/*_t*_*")}):
        o = prepare(s)
        med, inl = check(o)
        print(s, o, "depth reprojection: median %.3f mm, %.1f%% within 1 mm" % (med, 100 * inl))
        assert inl > 0.9, "poses/camera model inconsistent"
