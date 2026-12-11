"""Every matcher is get(name, device) -> f(img0, img1) -> (pts0, pts1), Nx2 float arrays in pixels.
Images are uint8 RGB (H, W, 3). Same keypoint budget everywhere so the comparison is fair."""
import cv2
import numpy as np

N = 2048
NAMES = ["sift", "orb", "xfeat", "xfeat-lg", "superpoint-lg", "disk-lg", "aliked-lg", "loftr", "roma"]


def _mnn(d0, d1, norm, ratio=None):
    """Mutual nearest neighbours (+ Lowe ratio test if ratio is set)."""
    m = cv2.BFMatcher(norm, crossCheck=ratio is None)
    if ratio is None:
        return [(a.queryIdx, a.trainIdx) for a in m.match(d0, d1)]
    return [(a.queryIdx, a.trainIdx) for a, b in m.knnMatch(d0, d1, k=2) if a.distance < ratio * b.distance]


def _cv(name):
    det = cv2.SIFT_create(N) if name == "sift" else cv2.ORB_create(N)

    def f(a, b):
        g = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        k0, d0 = det.detectAndCompute(g(a), None)
        k1, d1 = det.detectAndCompute(g(b), None)
        if d0 is None or d1 is None or len(k0) < 2 or len(k1) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2))
        m = _mnn(d0, d1, cv2.NORM_L2 if name == "sift" else cv2.NORM_HAMMING, 0.8 if name == "sift" else None)
        return (np.float32([k0[i].pt for i, _ in m]).reshape(-1, 2), np.float32([k1[j].pt for _, j in m]).reshape(-1, 2))

    return f


def _xfeat(name, device):
    import torch

    x = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=N, trust_repo=True).to(device).eval()
    if name == "xfeat":
        return lambda a, b: x.match_xfeat(a, b, top_k=N)

    def lg(a, b):  # XFeat features + LighterGlue matcher
        o0, o1 = (x.detectAndCompute(i, top_k=N)[0] for i in (a, b))
        o0["image_size"], o1["image_size"] = (a.shape[1], a.shape[0]), (b.shape[1], b.shape[0])
        p0, p1, _ = x.match_lighterglue(o0, o1)
        return p0, p1

    return lg


def _lightglue(feat, device):
    from lightglue import ALIKED, DISK, LightGlue, SuperPoint
    from lightglue.utils import numpy_image_to_torch, rbd

    ext = {"superpoint": SuperPoint, "disk": DISK, "aliked": ALIKED}[feat](max_num_keypoints=N).eval().to(device)
    mt = LightGlue(features=feat).eval().to(device)

    def f(a, b):
        f0, f1 = (ext.extract(numpy_image_to_torch(i).to(device)) for i in (a, b))
        m = rbd(mt({"image0": f0, "image1": f1}))["matches"]
        f0, f1 = rbd(f0), rbd(f1)
        return f0["keypoints"][m[:, 0]].cpu().numpy(), f1["keypoints"][m[:, 1]].cpu().numpy()

    return f


def _loftr(device):
    import kornia.feature as KF
    import torch

    m = KF.LoFTR(pretrained="outdoor").to(device).eval()

    def f(a, b):  # LoFTR wants gray, sides divisible by 8
        def prep(x):
            h, w = x.shape[0] // 8 * 8, x.shape[1] // 8 * 8
            return torch.from_numpy(cv2.cvtColor(x[:h, :w], cv2.COLOR_RGB2GRAY))[None, None].float().div(255).to(device)

        with torch.no_grad():
            o = m({"image0": prep(a), "image1": prep(b)})
        keep = o["confidence"] > 0.5
        return o["keypoints0"][keep].cpu().numpy(), o["keypoints1"][keep].cpu().numpy()

    return f


def _roma(device):
    from PIL import Image
    from romatch import roma_outdoor

    m = roma_outdoor(device=device, use_custom_corr=False)  # the CUDA-only fused kernel is not available on ROCm

    def f(a, b):
        h0, w0, h1, w1 = *a.shape[:2], *b.shape[:2]
        warp, cert = m.match(Image.fromarray(a), Image.fromarray(b), device=device)
        mt, _ = m.sample(warp, cert, num=N)
        p0, p1 = m.to_pixel_coordinates(mt, h0, w0, h1, w1)
        return p0.cpu().numpy(), p1.cpu().numpy()

    return f


def get(name, device="cuda"):
    if name in ("sift", "orb"):
        return _cv(name)
    if name in ("xfeat", "xfeat-lg"):
        return _xfeat(name, device)
    if name.endswith("-lg"):
        return _lightglue(name[:-3], device)
    return {"loftr": _loftr, "roma": _roma}[name](device)
