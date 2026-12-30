"""Realistic optical & camera augmentations for MTG binders, sleeves, and LGS lighting.

All operations use OpenCV + NumPy (Apache 2.0 / BSD) with zero heavy external dependencies.
"""

from __future__ import annotations

import math
import random
import cv2
import numpy as np


def apply_specular_glare(
    img: np.ndarray,
    rng: random.Random,
    strength: float | None = None,
    sleeve_mode: bool = False,
) -> np.ndarray:
    """Adds anisotropic LED/fluorescent plastic specular glare streaks & hotspots."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    if strength is None:
        strength = rng.uniform(0.30, 0.88 if not sleeve_mode else 0.95)

    # 1. Soft overhead ceiling strip light reflection (elongated rotated ellipse / band)
    num_streaks = rng.randint(1, 3 if sleeve_mode else 2)
    glare_layer = np.zeros((h, w), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(num_streaks):
        cx = rng.uniform(0.05 * w, 0.95 * w)
        cy = rng.uniform(0.05 * h, 0.95 * h)
        angle = rng.uniform(0, math.pi)
        sigma_x = rng.uniform(0.18 * w, 0.55 * w)
        sigma_y = rng.uniform(0.025 * h, 0.095 * h)

        dx = xx - cx
        dy = yy - cy
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        rx = dx * cos_a + dy * sin_a
        ry = -dx * sin_a + dy * cos_a

        blob = np.exp(-0.5 * ((rx / sigma_x) ** 2 + (ry / sigma_y) ** 2))
        peak = rng.uniform(0.45, 1.0)
        glare_layer = np.maximum(glare_layer, blob * peak)

    # 2. Optional sharp pinpoint phone-flash / bulb glare hotspot
    if rng.random() < 0.45:
        hx = rng.uniform(0.1 * w, 0.9 * w)
        hy = rng.uniform(0.1 * h, 0.9 * h)
        hr = rng.uniform(0.03 * min(h, w), 0.10 * min(h, w))
        hotspot = np.exp(-0.5 * (((xx - hx) ** 2 + (yy - hy) ** 2) / (hr**2)))
        glare_layer = np.maximum(glare_layer, hotspot * rng.uniform(0.75, 1.0))

    # Slight warm/cool tint typical of game store fluorescent / LED panels
    tint = np.array(
        [
            rng.uniform(0.92, 1.0),
            rng.uniform(0.94, 1.0),
            rng.uniform(0.90, 1.0),
        ],
        dtype=np.float32,
    )
    glare_rgb = glare_layer[:, :, None] * tint[None, None, :] * (255.0 * strength)
    # Screen-like blending preserves bright blown-out highlights naturally
    out = out + glare_rgb * (1.0 - out / 255.0 * 0.45)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_uneven_shadow(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulates phone/hand casting soft directional shadow across the binder page."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    angle = rng.uniform(0, 2 * math.pi)
    nx = math.cos(angle)
    ny = math.sin(angle)
    proj = (xx - w * 0.5) * nx + (yy - h * 0.5) * ny

    offset = rng.uniform(-0.3 * max(h, w), 0.3 * max(h, w))
    softness = rng.uniform(25.0, 95.0)
    mask = 1.0 / (1.0 + np.exp(-(proj - offset) / softness))
    darkness = rng.uniform(0.48, 0.82)
    illum = 1.0 - mask * (1.0 - darkness)

    # Occasional rounded phone corner silhouette shadow
    if rng.random() < 0.4:
        sx = rng.uniform(0.2 * w, 0.8 * w)
        sy = rng.uniform(0.6 * h, 1.05 * h)
        srx = rng.uniform(0.18 * w, 0.38 * w)
        sry = rng.uniform(0.22 * h, 0.45 * h)
        phone_shadow = np.exp(-0.5 * (((xx - sx) / srx) ** 2 + ((yy - sy) / sry) ** 2))
        illum = np.minimum(illum, 1.0 - phone_shadow * rng.uniform(0.25, 0.48))

    out = img.astype(np.float32) * illum[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_camera_optics(
    img: np.ndarray,
    rng: random.Random,
    blur_prob: float = 0.35,
) -> np.ndarray:
    """Applies white-balance shift, exposure/contrast, motion/defocus blur, noise & JPEG artifacts."""
    out = img.astype(np.float32)

    # White balance (tungsten warm <-> fluorescent cool)
    wb = np.array(
        [rng.uniform(0.86, 1.14), rng.uniform(0.94, 1.06), rng.uniform(0.86, 1.16)],
        dtype=np.float32,
    )
    out *= wb[None, None, :]

    # Exposure & contrast jitter
    alpha = rng.uniform(0.82, 1.18)
    beta = rng.uniform(-18.0, 18.0)
    out = out * alpha + beta
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Motion or Gaussian defocus blur
    if rng.random() < blur_prob:
        if rng.random() < 0.55:
            ksize = rng.choice([3, 5, 7])
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            angle = rng.uniform(0, math.pi)
            cx = ksize // 2
            dx = math.cos(angle)
            dy = math.sin(angle)
            for t in range(-cx, cx + 1):
                px = int(round(cx + t * dx))
                py = int(round(cx + t * dy))
                if 0 <= px < ksize and 0 <= py < ksize:
                    kernel[py, px] = 1.0
            s = float(kernel.sum())
            if s > 0:
                kernel /= s
                out = cv2.filter2D(out, -1, kernel)
        else:
            ksize = rng.choice([3, 5])
            out = cv2.GaussianBlur(out, (ksize, ksize), rng.uniform(0.4, 1.3))

    # Sensor ISO noise
    if rng.random() < 0.55:
        sigma = rng.uniform(2.0, 9.0)
        noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, sigma, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # JPEG compression artifacting (mimics Android ISP / YUV subsampling)
    if rng.random() < 0.65:
        q = rng.randint(52, 92)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return out
