"""3D Gaussian Splatting (gsplat) of one prepared C3VD sequence, scored on held-out frame blocks (8 of every 24 frames, 4-frame gap to training frames).
  python gaussian_splatting/train.py --seqs trans_t1_a --inits random depth xfeat --lights none cam                         # GT poses and depth
  python gaussian_splatting/train.py --seqs trans_t1_a --poses roma --depth prior --inits prior random --lights none cam   # from video only
--poses: gt or the method that made poses_<method>.npy (odometry/vo.py, odometry/*_poses.py). --depth: depth supervision (gt | prior from depth_prior.py | none).
GT is then used only to align the estimated poses to mm and to score. Writes <out>/<seq>_<init>_<light>/{metrics.json, test/*.jpg, scene.pt, scene.ply}."""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feature_matching"))
import degrade
from geometry import align_to

SC = 0.1  # mm -> cm: keeps the scene a few units wide, which the optimiser learning rates expect
dev = "cuda"
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/prepared/c3vd")
ap.add_argument("--seqs", nargs="+", default=["trans_t1_a"])
ap.add_argument("--inits", nargs="+", default=["depth"], choices=["random", "depth", "xfeat", "prior"], help="depth = backprojected GT depth, prior = backprojected depth prior (needs --poses)")
ap.add_argument("--lights", nargs="+", default=["none"], choices=["none", "cam"])
ap.add_argument("--poses", default="gt", help="gt, or the pose tag: poses_<tag>.npy from odometry/ (droid, xfeat-lg_ba, ...)")
ap.add_argument("--depth", default=None, choices=["gt", "prior", "none"], help="depth supervision in training: GT, gaussian_splatting/depth_prior.py output, or none")
ap.add_argument("--level", default="clean", choices=list(degrade.LEVELS), help="darken train and test frames (PSNR is then against the dark frames; depth and mesh errors stay comparable)")
ap.add_argument("--iters", type=int, default=7000)
ap.add_argument("--points", type=int, default=100_000, help="initial Gaussians")
ap.add_argument("--out", default="gaussian_splatting/results/runs")
a = ap.parse_args(None if __name__ == "__main__" else [])
a.depth = a.depth or ("gt" if a.poses == "gt" else "none")


def load(seq):
    d = f"{a.root}/{seq}"
    cam = json.load(open(d + "/camera.json"))
    P = np.load(d + "/poses.npy").astype(np.float64)
    prior = None
    if a.poses != "gt":  # estimated poses have arbitrary scale and frame: align to GT only so metrics are in mm and the mesh is comparable
        P, sc = align_to(np.load(f"{d}/poses_{a.poses}.npy"), P)
        if a.depth == "prior":
            prior = np.load(f"{d}/depth_prior_{a.poses}.npy").astype(np.float32) * sc * SC
    P[:, :3, 3] *= SC
    n = len(P)
    rgb = np.stack([degrade.level(cv2.imread(f"{d}/rgb/{i:04d}.png")[..., ::-1], a.level, seed=i) for i in range(n)])
    dep = np.stack([cv2.imread(f"{d}/depth/{i:04d}.png", cv2.IMREAD_UNCHANGED) for i in range(n)]).astype(np.float32) / 100 * SC  # cm
    return dict(K=np.array(cam["K"], np.float32), c2w=P, rgb=rgb, depth=dep, prior=prior, mesh=f"{d}/coverage_mesh.obj", n=n)


def backproject(D, i, step, key="depth"):
    """3D points (world, cm) and colours from frame i of a depth map (GT or prior), every `step`-th pixel."""
    K, d = D["K"], D[key][i]
    v, u = np.mgrid[0:d.shape[0]:step, 0:d.shape[1]:step]
    z = d[v, u]
    m = z > 0
    x = np.stack([(u[m] - K[0, 2]) / K[0, 0] * z[m], (v[m] - K[1, 2]) / K[1, 1] * z[m], z[m], np.ones(m.sum())], 0)
    return (D["c2w"][i] @ x)[:3].T, D["rgb"][i][v, u][m] / 255.0


def init_points(D, kind, train_ids):
    if kind in ("depth", "prior", "random"):
        P, C = zip(*[backproject(D, i, 6, "prior" if kind == "prior" else "depth") for i in train_ids[:: max(1, len(train_ids) // 60)]])
        P, C = np.concatenate(P), np.concatenate(C)
        sel = np.random.default_rng(0).choice(len(P), min(a.points, len(P)), replace=False)
        P, C = P[sel], C[sel]
        if kind == "random":  # same number of points, same bounding box, no geometry
            P = np.random.default_rng(0).uniform(P.min(0), P.max(0), P.shape)
            C = np.full_like(C, 0.5)
        return P, C
    import methods  # XFeat matches between frames 5 apart, triangulated with the known poses

    match = methods.get("xfeat", dev)
    K, Ps, Cs = D["K"].astype(np.float64), [], []
    for i in train_ids[::3]:
        j = i + 5
        if j >= D["n"]:
            continue
        p0, p1 = match(D["rgb"][i], D["rgb"][j])
        if len(p0) < 8:
            continue
        w2c = lambda k: np.linalg.inv(D["c2w"][k])[:3]
        X = cv2.triangulatePoints(K @ w2c(i), K @ w2c(j), p0.T.astype(np.float64), p1.T.astype(np.float64))
        X = (X[:3] / X[3]).T
        zi, zj = (w2c(i) @ np.c_[X, np.ones(len(X))].T)[2], (w2c(j) @ np.c_[X, np.ones(len(X))].T)[2]
        ok = (zi > 0.5) & (zj > 0.5) & (zi < 10) & np.isfinite(X).all(1)
        Ps.append(X[ok])
        Cs.append(D["rgb"][i][p0[ok][:, 1].astype(int), p0[ok][:, 0].astype(int)] / 255.0)
    return np.concatenate(Ps), np.concatenate(Cs)


def shade(albedo, depth, K, beta, r0):
    """Camera-mounted light as a soft correction that starts as 'no light model':
    albedo * cos(surface angle)^b0 * (r0 / distance)^(2*b1) * cos(angle off the optical axis)^b2 (light spread + vignetting, as in ColIAGS).
    Physics would give b0 = b1 = 1 for linear light; the camera's tone curve shifts them, so they are learned."""
    H, W = depth.shape
    v, u = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(depth)], -1)
    Pc = ray * depth.detach()[..., None]  # geometry is not trained through the shading term (keeps training stable)
    dx = F.pad(Pc[:, 1:] - Pc[:, :-1], (0, 0, 0, 1))
    dy = F.pad(Pc[1:] - Pc[:-1], (0, 0, 0, 0, 0, 1))
    n = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    r = Pc.norm(dim=-1).clamp(min=0.05)
    cos = (-(n * Pc).sum(-1) / r).abs().clamp(0.05, 1.0)
    axis = (Pc[..., 2] / r).clamp(0.05, 1.0)
    return albedo * (cos**beta[0] * (r0 / r) ** (2 * beta[1]) * axis ** beta[2])[..., None]


def render(params, c2w, K, W, H, light, beta, r0):
    view = torch.linalg.inv(torch.as_tensor(c2w, dtype=torch.float32, device=dev))[None]
    out, _, info = rasterization(params["means"], F.normalize(params["quats"], dim=-1), params["scales"].exp(), params["opacities"].sigmoid(),
                                 params["colors"].sigmoid(), view, torch.as_tensor(K, device=dev)[None], W, H, render_mode="RGB+ED", packed=False)
    rgb, dep = out[0, ..., :3], out[0, ..., 3]
    if light:
        rgb = shade(rgb, dep, torch.as_tensor(K, device=dev), beta, r0).clamp(0, 1)
    return rgb, dep, info


def ssim(x, y):
    import kornia.metrics as KM

    return KM.ssim(x.permute(2, 0, 1)[None], y.permute(2, 0, 1)[None], 11).mean()


def write_ply(path, p):
    """Standard 3DGS .ply (opens in web splat viewers). Colour is view-independent (SH degree 0); the light model is not part of the file."""
    g = lambda k: p[k].detach().cpu().numpy()
    n = len(g("means"))
    dc = (1 / (1 + np.exp(-g("colors"))) - 0.5) / 0.28209479
    q = F.normalize(p["quats"], dim=-1).detach().cpu().numpy()
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.concatenate([g("means"), np.zeros((n, 3)), dc, g("opacities")[:, None], g("scales"), q], 1).astype("<f4")
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + "".join(f"property float {k}\n" for k in names) + "end_header\n").encode())
        f.write(data.tobytes())


def run(seq, init, light):
    name = f"{seq}_{init}_{'cam' if light else 'none'}" + ("" if a.level == "clean" else "_" + a.level)
    out = f"{a.out}/{name}"
    os.makedirs(out + "/test", exist_ok=True)
    torch.manual_seed(0)
    D = load(seq)
    H, W = D["rgb"].shape[1:3]
    ids = np.arange(D["n"])
    test_ids, train_ids = ids[(ids % 24 >= 8) & (ids % 24 < 16)], ids[(ids % 24 < 4) | (ids % 24 >= 20)]
    P0, C0 = init_points(D, init, train_ids)
    d, _ = cKDTree(P0).query(P0, k=4)
    scale0 = np.clip(d[:, 1:].mean(1), 1e-3, None)
    N = len(P0)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(P0, dtype=torch.float32, device=dev)),
        "scales": torch.nn.Parameter(torch.log(torch.tensor(scale0, dtype=torch.float32, device=dev))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.rand(N, 4, device=dev)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.3, device=dev))),
        "colors": torch.nn.Parameter(torch.logit(torch.tensor(np.clip(C0, 0.02, 0.98), dtype=torch.float32, device=dev))),
    })
    scene_scale = float(np.linalg.norm(P0.max(0) - P0.min(0)) / 2)
    lr = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-2}
    opt = {k: torch.optim.Adam([params[k]], lr=lr[k]) for k in params}
    sup = {"gt": D["depth"], "prior": D["prior"], "none": None}[a.depth]  # depth used in the training loss (GT depth is then only for scoring)
    r0 = float(np.median(sup[sup > 0])) if sup is not None else float(np.median(np.linalg.norm(P0 - D["c2w"][train_ids[0], :3, 3], axis=1)) / 4)
    beta = torch.nn.Parameter(torch.zeros(3, device=dev))  # light exponents, start at "no light model"
    opt_l = torch.optim.Adam([beta], lr=1e-2)
    strat = DefaultStrategy(verbose=False, refine_stop_iter=int(a.iters * 0.6), reset_every=10**9)
    strat.check_sanity(params, opt)
    state = strat.initialize_state(scene_scale=scene_scale)
    rgb_t = torch.tensor(D["rgb"], device=dev)
    dep_t = torch.tensor(D["depth"], device=dev)  # GT, for scoring
    sup_t = torch.tensor(sup, device=dev) if sup is not None else None
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(a.iters):
        i = train_ids[np.random.randint(len(train_ids))]
        pred, dep, info = render(params, D["c2w"][i], D["K"], W, H, light, beta, r0)
        gt = rgb_t[i].float() / 255
        loss = 0.8 * (pred - gt).abs().mean() + 0.2 * (1 - ssim(pred, gt))
        if sup_t is not None:
            valid = sup_t[i] > 0
            loss = loss + 0.1 * ((dep - sup_t[i]).abs() * valid).sum() / valid.sum().clamp(min=1)
        strat.step_pre_backward(params, opt, state, step, info)
        loss.backward()
        strat.step_post_backward(params, opt, state, step, info, packed=False)
        for o in list(opt.values()) + ([opt_l] if light else []):
            o.step()
            o.zero_grad(set_to_none=True)
    train_s = time.time() - t0
    m = dict(seq=seq, level=a.level, poses=a.poses, depth=a.depth, init=init, light=bool(light), gaussians=int(params["means"].shape[0]), train_sec=round(train_s), gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20))
    ps, ss, ls, de = [], [], [], []
    import lpips

    lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    with torch.no_grad():
        for k, i in enumerate(test_ids):
            pred, dep, _ = render(params, D["c2w"][i], D["K"], W, H, light, beta, r0)
            gt = rgb_t[i].float() / 255
            mse = ((pred - gt) ** 2).mean()
            ps.append(float(-10 * torch.log10(mse)))
            ss.append(float(ssim(pred, gt)))
            ls.append(float(lp(pred.permute(2, 0, 1)[None] * 2 - 1, gt.permute(2, 0, 1)[None] * 2 - 1)))
            v = dep_t[i] > 0
            de.append(float(((dep - dep_t[i]).abs()[v]).mean() / SC))  # mm
            if k % max(1, len(test_ids) // 6) == 0:
                cv2.imwrite(f"{out}/test/{i:04d}.jpg", (torch.cat([gt, pred], 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[..., ::-1])
        mesh = np.array([[float(x) for x in l.split()[1:4]] for l in open(D["mesh"]) if l.startswith("v ")]) * SC
        dist, _ = cKDTree(mesh).query(params["means"][params["opacities"].sigmoid() > 0.5].cpu().numpy())
    m.update(psnr=round(float(np.mean(ps)), 2), ssim=round(float(np.mean(ss)), 3), lpips=round(float(np.mean(ls)), 3), depth_err_mm=round(float(np.mean(de)), 2),
             mesh_dist_mm=round(float(np.median(dist) / SC), 2), light_cos_exp=round(float(beta[0]), 2) if light else None, light_dist_exp=round(float(beta[1]), 2) if light else None, light_axis_exp=round(float(beta[2]), 2) if light else None)
    json.dump(m, open(out + "/metrics.json", "w"))
    torch.save({**{k: v.detach().cpu() for k, v in params.items()}, "beta": beta.detach().cpu(), "r0": r0, "light": bool(light), "seq": seq, "poses": a.poses}, out + "/scene.pt")
    write_ply(out + "/scene.ply", params)
    print(json.dumps(m), flush=True)
    open(f"{a.out}/summary.jsonl", "a").write(json.dumps(m) + "\n")


if __name__ == "__main__":
    os.makedirs(a.out, exist_ok=True)
    assert (a.poses == "gt") == (a.depth == "gt") and ("depth" not in a.inits or a.poses == "gt") and ("prior" not in a.inits or a.depth == "prior"), "GT depth goes with GT poses only; init 'prior' needs --depth prior"
    for s in a.seqs:
        for ini in a.inits:
            for lt in a.lights:
                run(s, ini, lt == "cam")
