import numpy as np


def degrade(img, gain=1.0, gamma=1.0, shot=0, read=0.0, vignette=0.0, seed=0):
    """Fake a darker, noisier, vignetted frame. img uint8 (H, W[, 3]).
    gain/gamma: x -> gain * x**gamma; shot: photons at full white (0 = no shot noise, lower = noisier);
    read: Gaussian read-noise sigma (0..1); vignette: 0..1 corner darkening."""
    x = gain * (img / 255.0) ** gamma
    if vignette:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[:h, :w]
        v = 1 - vignette * ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        x = x * (v if x.ndim == 2 else v[..., None])
    rng = np.random.default_rng(seed)
    if shot:
        x = rng.poisson(np.clip(x, 0, None) * shot) / shot
    if read:
        x = x + rng.normal(0, read, x.shape)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


LEVELS = {  # darker and noisier; gain scales brightness, shot = photons at full white, read = sensor noise
    "clean": {},
    "dim": dict(gain=0.5, shot=500, read=0.01, vignette=0.2),
    "dark": dict(gain=0.25, shot=200, read=0.015, vignette=0.4),
    "darker": dict(gain=0.12, shot=100, read=0.02, vignette=0.5),
}


def enhance(img, target=0.45, h=7):
    """Cheap low-light preprocessing: auto-exposure (scale so the 99th percentile of brightness sits at target*2), then
    non-local-means denoising scaled to the amplified noise. img uint8 (H, W, 3) -> uint8."""
    x = img.astype(np.float32)
    g = min(target * 2 * 255 / max(np.percentile(x.mean(2), 99), 1.0), 16.0)
    x = np.clip(x * g, 0, 255).astype(np.uint8)
    import cv2

    hh = min(h * g / 2, 35)  # noise grows with the gain, so does the filter strength
    return cv2.fastNlMeansDenoisingColored(x, None, hh, hh, 5, 15) if g > 1.5 else x


def level(img, name, seed=0):
    """degrade() with a named LEVELS preset; seed per frame so the noise differs between frames."""
    return img if name == "clean" else degrade(img, **LEVELS[name], seed=seed)
