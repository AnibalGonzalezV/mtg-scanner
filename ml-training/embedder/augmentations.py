"""Realistic augmentations for MTG visual embedder training.

Simulates Phase 2 detector residual corner jitter (2-4%) BEFORE the 160x224 perspective warp,
plus strong plastic binder/sleeve specular glare, LGS white-balance shifts, shadows, blur & JPEG.
"""

from __future__ import annotations

import random

import cv2
import numpy as np

from synthetic_gen.glare_augmentations import (
    apply_camera_optics,
    apply_specular_glare,
    apply_uneven_shadow,
)


def warp_with_corner_jitter(
    img_rgb: np.ndarray,
    rng: random.Random,
    out_w: int = 160,
    out_h: int = 224,
    jitter_range: tuple[float, float] = (0.02, 0.04),
) -> np.ndarray:
    """Applies 2-4% corner perturbation before warping to 160x224 (simulates YOLOX-Quad jitter)."""
    h, w = img_rgb.shape[:2]
    max_j = rng.uniform(jitter_range[0], jitter_range[1])

    src = np.array(
        [
            [rng.uniform(-max_j, max_j) * w, rng.uniform(-max_j, max_j) * h],
            [w + rng.uniform(-max_j, max_j) * w, rng.uniform(-max_j, max_j) * h],
            [w + rng.uniform(-max_j, max_j) * w, h + rng.uniform(-max_j, max_j) * h],
            [rng.uniform(-max_j, max_j) * w, h + rng.uniform(-max_j, max_j) * h],
        ],
        dtype=np.float32,
    )
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img_rgb,
        H,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(24, 24, 28),
    )


def augment_card_view(
    img_rgb: np.ndarray,
    rng: random.Random,
    out_w: int = 160,
    out_h: int = 224,
    jitter_range: tuple[float, float] = (0.02, 0.04),
    glare_prob: float = 0.75,
    shadow_prob: float = 0.50,
    blur_prob: float = 0.35,
) -> np.ndarray:
    """Produces one realistic augmented 160x224 RGB view of a single card face."""
    view = warp_with_corner_jitter(img_rgb, rng, out_w=out_w, out_h=out_h, jitter_range=jitter_range)
    if rng.random() < glare_prob:
        view = apply_specular_glare(view, rng, strength=rng.uniform(0.22, 0.85), sleeve_mode=True)
    if rng.random() < shadow_prob:
        view = apply_uneven_shadow(view, rng)
    view = apply_camera_optics(view, rng, blur_prob=blur_prob)
    return view
