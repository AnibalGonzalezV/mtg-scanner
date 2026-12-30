"""Procedural compositor for MTG synthetic scenes:
  - 60% 3x3 plastic binder pages (with pocket seams, optional inner/outer sleeves, glare, 3D tilt, edge crops)
  - 30% Messy tabletops & playmats (0-360 deg rotations, <=18% overlap, contact shadows)
  - 10% Hard negatives (empty binders, richly illustrated playmat-like backgrounds with NO cards, empty sleeves)

Canonical corner order: 0=TL, 1=TR, 2=BR, 3=BL (clockwise in card frame; edge 0->1 is short side 63mm).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .glare_augmentations import (
    apply_camera_optics,
    apply_specular_glare,
    apply_uneven_shadow,
)

MTG_CARD_ASPECT = 63.0 / 88.0  # ~0.7159


@dataclass
class CardInstance:
    """Single ground-truth MTG card annotation on canvas."""

    corners: np.ndarray  # shape (4, 2) float32 in canvas pixel coordinates (0:TL,1:TR,2:BR,3:BL)
    bbox_xyxy: np.ndarray  # shape (4,) float32 [x1, y1, x2, y2] clipped to [0, canvas]
    visibility: float  # fraction of original quad area inside [0, canvas]
    sleeved: bool
    scryfall_id: str


@dataclass
class SyntheticScene:
    image: np.ndarray  # RGB uint8 (H, W, 3)
    scene_type: str  # "binder_3x3" | "tabletop" | "hard_negative"
    instances: list[CardInstance]


def _polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip_polygon_to_rect(pts: np.ndarray, w: float, h: float) -> np.ndarray:
    """Sutherland-Hodgman polygon clipping against [0, w] x [0, h]."""

    def clip_edge(poly: list[tuple[float, float]], inside_fn, intersect_fn):
        if not poly:
            return []
        output: list[tuple[float, float]] = []
        s = poly[-1]
        for e in poly:
            if inside_fn(e):
                if not inside_fn(s):
                    output.append(intersect_fn(s, e))
                output.append(e)
            elif inside_fn(s):
                output.append(intersect_fn(s, e))
            s = e
        return output

    def intersect_x(p1, p2, x_val):
        dx = p2[0] - p1[0]
        t = 0.0 if abs(dx) < 1e-8 else (x_val - p1[0]) / dx
        return (x_val, p1[1] + t * (p2[1] - p1[1]))

    def intersect_y(p1, p2, y_val):
        dy = p2[1] - p1[1]
        t = 0.0 if abs(dy) < 1e-8 else (y_val - p1[1]) / dy
        return (p1[0] + t * (p2[0] - p1[0]), y_val)

    poly = [(float(p[0]), float(p[1])) for p in pts]
    poly = clip_edge(poly, lambda p: p[0] >= 0.0, lambda a, b: intersect_x(a, b, 0.0))
    poly = clip_edge(poly, lambda p: p[0] <= w, lambda a, b: intersect_x(a, b, w))
    poly = clip_edge(poly, lambda p: p[1] >= 0.0, lambda a, b: intersect_y(a, b, 0.0))
    poly = clip_edge(poly, lambda p: p[1] <= h, lambda a, b: intersect_y(a, b, h))
    return np.array(poly, dtype=np.float32) if poly else np.zeros((0, 2), dtype=np.float32)


def _compute_card_visibility(
    corners: np.ndarray,
    canvas_size: int,
    min_visibility: float = 0.45,
    max_oob_frac: float = 0.25,
) -> tuple[bool, float, np.ndarray]:
    """Applies the crop-edge labeling rule so hallucinated corners are never taught.

    Keeps a card GT only if:
      1. Clipped area >= min_visibility * original quad area.
      2. At least 2 corners lie strictly inside [0, canvas_size].
      3. All projected corners lie within [-max_oob_frac, 1 + max_oob_frac] * canvas_size.
    """
    orig_area = _polygon_area(corners)
    if orig_area < 200.0:
        return False, 0.0, np.zeros(4, dtype=np.float32)

    clipped = _clip_polygon_to_rect(corners, float(canvas_size), float(canvas_size))
    if len(clipped) < 3:
        return False, 0.0, np.zeros(4, dtype=np.float32)

    vis = _polygon_area(clipped) / max(orig_area, 1e-6)
    inside = (
        (corners[:, 0] >= 0.0)
        & (corners[:, 0] <= float(canvas_size))
        & (corners[:, 1] >= 0.0)
        & (corners[:, 1] <= float(canvas_size))
    )
    lo = -max_oob_frac * canvas_size
    hi = (1.0 + max_oob_frac) * canvas_size
    in_bounds_margin = bool(
        np.all(corners[:, 0] >= lo)
        and np.all(corners[:, 0] <= hi)
        and np.all(corners[:, 1] >= lo)
        and np.all(corners[:, 1] <= hi)
    )

    x1 = float(np.min(clipped[:, 0]))
    y1 = float(np.min(clipped[:, 1]))
    x2 = float(np.max(clipped[:, 0]))
    y2 = float(np.max(clipped[:, 1]))
    bbox = np.array([x1, y1, x2, y2], dtype=np.float32)

    keep = (vis >= min_visibility) and (int(inside.sum()) >= 2) and in_bounds_margin
    return keep, float(vis), bbox


def _make_background_playmat(h: int, w: int, rng: random.Random, rich_negative: bool = False) -> np.ndarray:
    """Synthesizes colorful, high-contrast illustrated playmat textures (hard negative background)."""
    # Smooth multi-frequency plasma / fantasy sky gradient
    palette = [
        (rng.randint(15, 220), rng.randint(15, 190), rng.randint(25, 235)),
        (rng.randint(15, 235), rng.randint(15, 210), rng.randint(15, 225)),
        (rng.randint(10, 140), rng.randint(10, 140), rng.randint(20, 180)),
    ]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t1 = (np.sin(xx / rng.uniform(35, 95) + rng.uniform(0, 6)) + 1.0) * 0.5
    t2 = (np.cos(yy / rng.uniform(35, 95) + rng.uniform(0, 6)) + 1.0) * 0.5
    mix = np.clip(0.55 * t1 + 0.45 * t2, 0.0, 1.0)[:, :, None]
    c0 = np.array(palette[0], dtype=np.float32)[None, None, :]
    c1 = np.array(palette[1], dtype=np.float32)[None, None, :]
    bg = c0 * (1.0 - mix) + c1 * mix
    bg = np.clip(bg, 0, 255).astype(np.uint8)

    # Geometric frames / art-like silhouettes / runes that fool naive box detectors!
    num_shapes = rng.randint(10, 22) if rich_negative else rng.randint(4, 12)
    for _ in range(num_shapes):
        color = (rng.randint(10, 245), rng.randint(10, 245), rng.randint(10, 245))
        kind = rng.choice(["poly", "circle", "rect", "line", "zone"])
        if kind == "poly":
            pts = np.array(
                [[rng.randint(-40, w + 40), rng.randint(-40, h + 40)] for _ in range(rng.randint(3, 6))],
                dtype=np.int32,
            )
            cv2.fillPoly(bg, [pts], color)
        elif kind == "circle":
            cv2.circle(
                bg,
                (rng.randint(0, w), rng.randint(0, h)),
                rng.randint(15, 95),
                color,
                thickness=rng.choice([-1, 2, 4]),
            )
        elif kind == "rect":
            # Playmat deck/graveyard zone outlines (very common false-positive triggers!)
            x1 = rng.randint(0, int(0.75 * w))
            y1 = rng.randint(0, int(0.75 * h))
            rw = rng.randint(45, 160)
            rh = int(rw / MTG_CARD_ASPECT * rng.uniform(0.75, 1.25))
            thickness = rng.choice([2, 3, -1 if rng.random() < 0.25 else 2])
            cv2.rectangle(bg, (x1, y1), (x1 + rw, y1 + rh), color, thickness=thickness)
        elif kind == "zone":
            # Skewed card-sized illustration panel inside the mat
            cx, cy = rng.randint(40, w - 40), rng.randint(40, h - 40)
            angle = rng.uniform(0, 360)
            rect = ((cx, cy), (rng.randint(50, 130), rng.randint(70, 160)), angle)
            box = cv2.boxPoints(rect).astype(np.int32)
            cv2.polylines(bg, [box], True, color, thickness=rng.randint(2, 5))
        else:
            cv2.line(
                bg,
                (rng.randint(0, w), rng.randint(0, h)),
                (rng.randint(0, w), rng.randint(0, h)),
                color,
                thickness=rng.randint(1, 5),
            )

    # Blend fabric grain
    bg = cv2.GaussianBlur(bg, (5, 5), 1.4)
    grain = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, 6.0, bg.shape)
    bg = np.clip(bg.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    # Stitched playmat border occasionally visible near frame edges
    if rng.random() < 0.4:
        b_col = (rng.randint(10, 45), rng.randint(10, 45), rng.randint(10, 45))
        cv2.rectangle(bg, (0, 0), (w - 1, h - 1), b_col, thickness=rng.randint(4, 12))
    return bg


def _make_background_wood_or_table(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Synthesizes wood grain / LGS folding table / felt surfaces."""
    mode = rng.choice(["wood", "felt", "laminate"])
    if mode == "wood":
        base = np.array(
            [rng.randint(75, 165), rng.randint(50, 118), rng.randint(28, 78)],
            dtype=np.float32,
        )
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        stripes = (
            np.sin(yy / rng.uniform(5.0, 14.0) + np.sin(xx / rng.uniform(55.0, 130.0)) * 1.8) * 14.0
            + np.sin(yy / rng.uniform(22.0, 48.0)) * 10.0
        )
        img = base[None, None, :] + stripes[:, :, None]
        if rng.random() < 0.5:
            img = np.transpose(img, (1, 0, 2))
    elif mode == "felt":
        base = np.array(
            [rng.randint(18, 65), rng.randint(28, 95), rng.randint(22, 85)],
            dtype=np.float32,
        )
        img = np.broadcast_to(base, (h, w, 3)).copy()
    else:
        v = rng.randint(35, 225)
        img = np.full((h, w, 3), [v, v + rng.randint(-6, 6), v + rng.randint(-6, 6)], dtype=np.float32)

    noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, rng.uniform(3.0, 8.5), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def _wrap_card_in_sleeve(
    card_rgb: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Optionally wraps a card inside a colored or clear matte TCG sleeve.

    Returns (sleeved_image, card_inner_corners_in_sleeved_img, is_sleeved).
    NOTE: We keep GT corners on the **actual card edge** (not outer sleeve lip) because
    accurate card-frame alignment improves embedder warp consistency in Phase 3.
    """
    ch, cw = card_rgb.shape[:2]
    # Matte colored sleeves (black, dark blue, red, emerald, purple, white, gold) or clear penny sleeves
    sleeve_colors = [
        (22, 22, 26),
        (240, 240, 244),
        (18, 52, 118),
        (132, 24, 30),
        (20, 88, 52),
        (82, 34, 118),
        (195, 165, 92),
        None,  # clear/penny sleeve with glossy translucent edge
    ]
    color = rng.choice(sleeve_colors)
    pad_lr = int(round(cw * rng.uniform(0.025, 0.055)))
    pad_t = int(round(ch * rng.uniform(0.020, 0.065)))
    pad_b = int(round(ch * rng.uniform(0.020, 0.045)))

    sh = ch + pad_t + pad_b
    sw = cw + 2 * pad_lr

    if color is None:
        sleeve = np.full((sh, sw, 3), 225, dtype=np.uint8)
        alpha = np.full((sh, sw), 95, dtype=np.uint8)
        rgba = np.dstack([sleeve, alpha])
    else:
        rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
        rgba[:, :, :3] = color
        rgba[:, :, 3] = 255
        # Subtle matte plastic rim shading
        cv2.rectangle(rgba, (1, 1), (sw - 2, sh - 2), (*[min(255, c + 28) for c in color], 255), thickness=1)

    # Rounded sleeve outer corners mask
    mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.rectangle(mask, (4, 0), (sw - 5, sh - 1), 255, -1)
    cv2.rectangle(mask, (0, 4), (sw - 1, sh - 5), 255, -1)
    for cx, cy in [(4, 4), (sw - 5, 4), (4, sh - 5), (sw - 5, sh - 5)]:
        cv2.circle(mask, (cx, cy), 4, 255, -1)
    rgba[:, :, 3] = np.minimum(rgba[:, :, 3], mask)

    # Composite card inside sleeve
    rgba[pad_t : pad_t + ch, pad_lr : pad_lr + cw, :3] = card_rgb
    rgba[pad_t : pad_t + ch, pad_lr : pad_lr + cw, 3] = 255

    # Local specular sheen directly on the sleeve surface
    if rng.random() < 0.7:
        sheen = apply_specular_glare(
            rgba[:, :, :3], rng, strength=rng.uniform(0.18, 0.45), sleeve_mode=True
        )
        rgba[:, :, :3] = sheen

    # Actual card inner corners inside the sleeved image
    inner_corners = np.array(
        [
            [pad_lr, pad_t],
            [pad_lr + cw, pad_t],
            [pad_lr + cw, pad_t + ch],
            [pad_lr, pad_t + ch],
        ],
        dtype=np.float32,
    )
    return rgba, inner_corners, True


def _random_card_rgba(
    card_rgb: np.ndarray,
    rng: random.Random,
    sleeve_prob: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if rng.random() < sleeve_prob:
        return _wrap_card_in_sleeve(card_rgb, rng)

    ch, cw = card_rgb.shape[:2]
    rgba = np.zeros((ch, cw, 4), dtype=np.uint8)
    rgba[:, :, :3] = card_rgb
    # Slightly rounded MTG corners (~3 mm radius on 63 mm width)
    r = max(2, int(round(cw * 0.042)))
    mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (cw - r - 1, ch - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (cw - 1, ch - r - 1), 255, -1)
    for cx, cy in [(r, r), (cw - r - 1, r), (r, ch - r - 1), (cw - r - 1, ch - r - 1)]:
        cv2.circle(mask, (cx, cy), r, 255, -1)
    rgba[:, :, 3] = mask

    inner_corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    return rgba, inner_corners, False


def _alpha_composite_warped(
    canvas: np.ndarray,
    sprite_rgba: np.ndarray,
    H: np.ndarray,
    add_shadow: bool = True,
    shadow_offset: tuple[int, int] = (4, 5),
) -> None:
    h, w = canvas.shape[:2]
    warped = cv2.warpPerspective(
        sprite_rgba,
        H,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    alpha = warped[:, :, 3:4].astype(np.float32) / 255.0

    if add_shadow:
        dx, dy = shadow_offset
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(warped[:, :, 3], M, (w, h))
        sh = cv2.GaussianBlur(sh, (9, 9), 2.5).astype(np.float32) / 255.0
        canvas_f = canvas.astype(np.float32) * (1.0 - 0.35 * sh[:, :, None])
        canvas[:] = np.clip(canvas_f, 0, 255).astype(np.uint8)

    fg = warped[:, :, :3].astype(np.float32)
    bg = canvas.astype(np.float32)
    canvas[:] = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)


def _perspective_homography_for_plane(
    plane_w: int,
    plane_h: int,
    canvas_size: int,
    rng: random.Random,
    max_tilt_frac: float = 0.14,
    edge_crop_prob: float = 0.35,
) -> np.ndarray:
    """Computes a 3D-like perspective homography mapping the full binder plane onto the canvas."""
    scale = rng.uniform(0.68, 1.18 if rng.random() < edge_crop_prob else 0.96)
    out_w = plane_w * scale
    out_h = plane_h * scale
    fit = min(canvas_size / out_w, canvas_size / out_h) * scale

    tw = plane_w * fit
    th = plane_h * fit

    # Allow slight off-center shifts so edge cards get realistically partially cropped
    if rng.random() < edge_crop_prob:
        cx = canvas_size * rng.uniform(0.28, 0.72)
        cy = canvas_size * rng.uniform(0.28, 0.72)
    else:
        cx = canvas_size * rng.uniform(0.44, 0.56)
        cy = canvas_size * rng.uniform(0.44, 0.56)

    angle_deg = rng.uniform(-18.0, 18.0)
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    base = np.array(
        [
            [-tw * 0.5, -th * 0.5],
            [tw * 0.5, -th * 0.5],
            [tw * 0.5, th * 0.5],
            [-tw * 0.5, th * 0.5],
        ],
        dtype=np.float32,
    )
    rot = np.stack(
        [
            base[:, 0] * cos_t - base[:, 1] * sin_t + cx,
            base[:, 0] * sin_t + base[:, 1] * cos_t + cy,
        ],
        axis=1,
    )

    # Perspective trapezoid tilt along X or Y (simulates angled phone camera over binder)
    tx = tw * rng.uniform(-max_tilt_frac, max_tilt_frac)
    ty = th * rng.uniform(-max_tilt_frac, max_tilt_frac)
    dst = rot + np.array(
        [
            [tx, ty],
            [-tx, ty * 0.4],
            [-tx * 0.6, -ty],
            [tx * 0.6, -ty * 0.4],
        ],
        dtype=np.float32,
    )
    src = np.array([[0, 0], [plane_w, 0], [plane_w, plane_h], [0, plane_h]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def _apply_homography_pts(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts_h = pts.reshape(-1, 1, 2).astype(np.float32)
    return cv2.perspectiveTransform(pts_h, H).reshape(-1, 2)


def generate_binder_scene(
    card_pool: list[dict[str, Any]],
    rng: random.Random,
    canvas_size: int = 512,
    sleeve_prob: float = 0.75,
    min_card_visibility: float = 0.45,
    glare_prob: float = 0.80,
    blur_prob: float = 0.35,
    shadow_prob: float = 0.55,
    empty_binder: bool = False,
) -> SyntheticScene:
    """Renders a 3x3 plastic binder page with pocket seams, sleeves, glare & 3D perspective."""
    # Underlying desk / playmat seen around binder borders
    if rng.random() < 0.45:
        bg = _make_background_playmat(canvas_size, canvas_size, rng)
    else:
        bg = _make_background_wood_or_table(canvas_size, canvas_size, rng)

    # Binder page backing sheet (black, dark gray, white, navy, or transparent over table)
    backing_palette = [
        (16, 16, 20),
        (26, 26, 30),
        (225, 225, 228),
        (22, 34, 62),
        (45, 20, 24),
        None,  # transparent 9-pocket sheet
    ]
    backing_color = rng.choice(backing_palette)

    card_w, card_h = 180, 251
    gap_x = rng.randint(14, 24)
    gap_y = rng.randint(14, 24)
    margin_x = rng.randint(24, 48)
    margin_y = rng.randint(24, 44)
    plane_w = 3 * card_w + 2 * gap_x + 2 * margin_x
    plane_h = 3 * card_h + 2 * gap_y + 2 * margin_y

    sheet = np.zeros((plane_h, plane_w, 4), dtype=np.uint8)
    if backing_color is None:
        sheet[:, :, :3] = (235, 238, 242)
        sheet[:, :, 3] = 28
    else:
        sheet[:, :, :3] = backing_color
        sheet[:, :, 3] = 255

    # Binder spine punched holes strip on left or right
    spine_left = rng.random() < 0.5
    spine_x = 12 if spine_left else plane_w - 12
    for hy in np.linspace(45, plane_h - 45, rng.choice([3, 11])):
        cv2.circle(sheet, (spine_x, int(hy)), 7, (200, 200, 205, 80), -1)

    H_plane = _perspective_homography_for_plane(plane_w, plane_h, canvas_size, rng)

    # Render backing sheet first
    _alpha_composite_warped(bg, sheet, H_plane, add_shadow=True, shadow_offset=(5, 7))

    # Draw cards into 3x3 pockets
    instances: list[CardInstance] = []
    pocket_fill_prob = 0.0 if empty_binder else rng.uniform(0.55, 1.0)
    seam_overlay = np.zeros((plane_h, plane_w, 4), dtype=np.uint8)

    for r in range(3):
        for c in range(3):
            px = margin_x + c * (card_w + gap_x)
            py = margin_y + r * (card_h + gap_y)

            # Pocket seam highlight (ultrasonic weld lines on plastic 9-pocket sheets)
            cv2.rectangle(
                seam_overlay,
                (px - 5, py - 5),
                (px + card_w + 5, py + card_h + 5),
                (235, 240, 248, rng.randint(55, 120)),
                thickness=2,
            )

            if empty_binder or rng.random() > pocket_fill_prob:
                continue

            entry = rng.choice(card_pool)
            sprite, inner_corners, is_sleeved = _random_card_rgba(
                entry["image"], rng, sleeve_prob=sleeve_prob
            )
            sh, sw = sprite.shape[:2]

            # Slight natural wobble inside each pocket
            jx = rng.uniform(-6.0, 6.0)
            jy = rng.uniform(-6.0, 6.0)
            jrot = math.radians(rng.uniform(-3.0, 3.0))

            # Fit sprite into pocket cell preserving aspect ratio
            fit = min(card_w / sw, card_h / sh) * rng.uniform(0.95, 1.03)
            cx_cell = px + card_w * 0.5 + jx
            cy_cell = py + card_h * 0.5 + jy

            local_src = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
            centered = (local_src - np.array([sw * 0.5, sh * 0.5], dtype=np.float32)) * fit
            cos_j, sin_j = math.cos(jrot), math.sin(jrot)
            local_dst = np.stack(
                [
                    centered[:, 0] * cos_j - centered[:, 1] * sin_j + cx_cell,
                    centered[:, 0] * sin_j + centered[:, 1] * cos_j + cy_cell,
                ],
                axis=1,
            ).astype(np.float32)
            H_local = cv2.getPerspectiveTransform(local_src, local_dst)
            H_total = H_plane @ H_local

            _alpha_composite_warped(bg, sprite, H_total, add_shadow=False)

            canvas_corners = _apply_homography_pts(H_total, inner_corners)
            keep, vis, bbox = _compute_card_visibility(
                canvas_corners, canvas_size, min_visibility=min_card_visibility
            )
            if keep:
                instances.append(
                    CardInstance(
                        corners=canvas_corners,
                        bbox_xyxy=bbox,
                        visibility=vis,
                        sleeved=is_sleeved,
                        scryfall_id=entry["scryfall_id"],
                    )
                )

    # Render translucent pocket weld seams ON TOP of cards
    _alpha_composite_warped(bg, seam_overlay, H_plane, add_shadow=False)

    # Page-wide specular glare from plastic sheet
    if rng.random() < glare_prob:
        bg = apply_specular_glare(bg, rng, sleeve_mode=True)
    if rng.random() < shadow_prob:
        bg = apply_uneven_shadow(bg, rng)
    bg = apply_camera_optics(bg, rng, blur_prob=blur_prob)

    return SyntheticScene(
        image=bg,
        scene_type="hard_negative" if empty_binder else "binder_3x3",
        instances=instances,
    )


def generate_tabletop_scene(
    card_pool: list[dict[str, Any]],
    rng: random.Random,
    canvas_size: int = 512,
    sleeve_prob: float = 0.55,
    min_card_visibility: float = 0.45,
    max_overlap: float = 0.18,
    glare_prob: float = 0.55,
    blur_prob: float = 0.35,
    shadow_prob: float = 0.50,
) -> SyntheticScene:
    """Renders scattered MTG cards on wooden tables or illustrated playmats with 0-360 deg rotation."""
    if rng.random() < 0.55:
        bg = _make_background_playmat(canvas_size, canvas_size, rng)
    else:
        bg = _make_background_wood_or_table(canvas_size, canvas_size, rng)

    num_cards = rng.randint(1, 8)
    occ_mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    instances: list[CardInstance] = []

    for _ in range(num_cards * 3):
        if len(instances) >= num_cards:
            break
        entry = rng.choice(card_pool)
        sprite, inner_corners, is_sleeved = _random_card_rgba(
            entry["image"], rng, sleeve_prob=sleeve_prob
        )
        sh, sw = sprite.shape[:2]

        target_w = rng.uniform(0.16 * canvas_size, 0.34 * canvas_size)
        scale = target_w / sw
        tw, th = sw * scale, sh * scale

        # Allow centers near borders to create realistic partial-edge crops
        cx = rng.uniform(0.08 * canvas_size, 0.92 * canvas_size)
        cy = rng.uniform(0.08 * canvas_size, 0.92 * canvas_size)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        cos_a, sin_a = math.cos(angle), math.sin(angle)

        local_src = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
        base = np.array(
            [[-tw * 0.5, -th * 0.5], [tw * 0.5, -th * 0.5], [tw * 0.5, th * 0.5], [-tw * 0.5, th * 0.5]],
            dtype=np.float32,
        )
        tilt = rng.uniform(-0.08, 0.08)
        base += np.array(
            [[tilt * tw, 0], [-tilt * tw, tilt * th], [-tilt * tw, -tilt * th], [tilt * tw, 0]],
            dtype=np.float32,
        )
        dst = np.stack(
            [
                base[:, 0] * cos_a - base[:, 1] * sin_a + cx,
                base[:, 0] * sin_a + base[:, 1] * cos_a + cy,
            ],
            axis=1,
        ).astype(np.float32)

        H = cv2.getPerspectiveTransform(local_src, dst)
        canvas_corners = _apply_homography_pts(H, inner_corners)
        keep, vis, bbox = _compute_card_visibility(
            canvas_corners, canvas_size, min_visibility=min_card_visibility
        )
        if not keep:
            continue

        # Enforce controlled overlap (<= max_overlap) so cards stay recognizable
        cand_mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        cv2.fillPoly(cand_mask, [np.round(canvas_corners).astype(np.int32)], 1)
        cand_area = int(cand_mask.sum())
        if cand_area <= 0:
            continue
        overlap_ratio = int((cand_mask & occ_mask).sum()) / float(cand_area)
        if overlap_ratio > max_overlap:
            continue

        _alpha_composite_warped(bg, sprite, H, add_shadow=True, shadow_offset=(3, 5))
        occ_mask |= cand_mask
        instances.append(
            CardInstance(
                corners=canvas_corners,
                bbox_xyxy=bbox,
                visibility=vis,
                sleeved=is_sleeved,
                scryfall_id=entry["scryfall_id"],
            )
        )

    if rng.random() < glare_prob:
        bg = apply_specular_glare(bg, rng, strength=rng.uniform(0.18, 0.52), sleeve_mode=False)
    if rng.random() < shadow_prob:
        bg = apply_uneven_shadow(bg, rng)
    bg = apply_camera_optics(bg, rng, blur_prob=blur_prob)

    return SyntheticScene(image=bg, scene_type="tabletop", instances=instances)


def generate_hard_negative_scene(
    rng: random.Random,
    canvas_size: int = 512,
    blur_prob: float = 0.35,
) -> SyntheticScene:
    """Renders scenes with ZERO MTG cards to suppress false positives:
    illustrated playmats with card-sized art panels, empty binder pages, empty sleeves & deckboxes.
    """
    kind = rng.choice(["illustrated_playmat", "empty_binder", "empty_sleeves"])
    if kind == "empty_binder":
        return generate_binder_scene(
            card_pool=[],
            rng=rng,
            canvas_size=canvas_size,
            empty_binder=True,
            blur_prob=blur_prob,
        )

    bg = _make_background_playmat(canvas_size, canvas_size, rng, rich_negative=True)
    if kind == "empty_sleeves":
        for _ in range(rng.randint(1, 4)):
            sw = rng.randint(85, 145)
            sh = int(round(sw / MTG_CARD_ASPECT))
            color = rng.choice([(20, 20, 24), (24, 58, 128), (138, 28, 32), (230, 232, 236)])
            rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
            rgba[:, :, :3] = color
            rgba[:, :, 3] = 255
            rgba[:, :, :3] = apply_specular_glare(rgba[:, :, :3], rng, strength=0.35, sleeve_mode=True)
            angle = rng.uniform(0, 2 * math.pi)
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            cx = rng.uniform(0.15 * canvas_size, 0.85 * canvas_size)
            cy = rng.uniform(0.15 * canvas_size, 0.85 * canvas_size)
            src = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
            base = np.array([[-sw / 2, -sh / 2], [sw / 2, -sh / 2], [sw / 2, sh / 2], [-sw / 2, sh / 2]], dtype=np.float32)
            dst = np.stack([base[:, 0] * cos_a - base[:, 1] * sin_a + cx, base[:, 0] * sin_a + base[:, 1] * cos_a + cy], axis=1).astype(np.float32)
            H = cv2.getPerspectiveTransform(src, dst)
            _alpha_composite_warped(bg, rgba, H, add_shadow=True)

    if rng.random() < 0.55:
        bg = apply_specular_glare(bg, rng, strength=rng.uniform(0.20, 0.55))
    bg = apply_camera_optics(bg, rng, blur_prob=blur_prob)
    return SyntheticScene(image=bg, scene_type="hard_negative", instances=[])
