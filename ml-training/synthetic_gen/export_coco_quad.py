"""Exports synthetic MTG scenes in COCO-Quad JSON format + visual debug grids.

Draws canonical corner indices (0:TL, 1:TR, 2:BR, 3:BL) on debug grids so glare,
sleeves, edge crops, and hard negatives can be inspected visually before Colab training.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from .binder_compositor import (
    SyntheticScene,
    generate_binder_scene,
    generate_hard_negative_scene,
    generate_tabletop_scene,
)

CORNER_COLORS = [
    (255, 64, 64),   # 0: TL (Red)
    (64, 220, 64),   # 1: TR (Green)
    (64, 160, 255),  # 2: BR (Blue)
    (255, 220, 40),  # 3: BL (Yellow)
]
CORNER_LABELS = ["0:TL", "1:TR", "2:BR", "3:BL"]


def load_card_pool(manifest_path: Path) -> list[dict[str, Any]]:
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool: list[dict[str, Any]] = []
    for item in entries:
        bgr = cv2.imread(item["local_path"], cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Normalize base resolution to speed up composition while preserving sharpness
        rgb = cv2.resize(rgb, (220, 307), interpolation=cv2.INTER_AREA)
        pool.append({**item, "image": rgb})
    if not pool:
        raise RuntimeError(f"No readable card images found from {manifest_path}")
    return pool


def draw_debug_overlay(scene: SyntheticScene) -> np.ndarray:
    vis = scene.image.copy()
    h, w = vis.shape[:2]
    cv2.putText(
        vis,
        f"{scene.scene_type} ({len(scene.instances)} cards)",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"{scene.scene_type} ({len(scene.instances)} cards)",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (20, 220, 120) if scene.instances else (255, 110, 80),
        1,
        cv2.LINE_AA,
    )

    for inst in scene.instances:
        pts = np.round(inst.corners).astype(np.int32)
        color = (0, 255, 180) if inst.sleeved else (0, 200, 255)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        # Draw subtle clipped AABB
        x1, y1, x2, y2 = [int(round(v)) for v in inst.bbox_xyxy]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (180, 180, 180), 1)

        # Draw canonical numbered corners
        for i in range(4):
            cx = int(round(np.clip(inst.corners[i, 0], 4, w - 5)))
            cy = int(round(np.clip(inst.corners[i, 1], 4, h - 5)))
            cv2.circle(vis, (cx, cy), 4, CORNER_COLORS[i], -1, lineType=cv2.LINE_AA)
            tx = int(np.clip(cx + (4 if cx < w - 45 else -38), 2, w - 40))
            ty = int(np.clip(cy + (12 if cy < h - 18 else -6), 12, h - 4))
            cv2.putText(vis, CORNER_LABELS[i], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, CORNER_LABELS[i], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CORNER_COLORS[i], 1, cv2.LINE_AA)
    return vis


def save_debug_grid(scenes: list[SyntheticScene], out_path: Path, cols: int = 3) -> None:
    if not scenes:
        return
    tiles = [draw_debug_overlay(s) for s in scenes]
    h, w = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / cols)
    grid = np.full((rows * h, cols * w, 3), 24, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def generate_split(
    card_pool: list[dict[str, Any]],
    out_dir: Path,
    num_images: int,
    seed: int = 42,
    canvas_size: int = 512,
    scene_probs: dict[str, float] | None = None,
    sleeve_prob: float = 0.75,
    min_card_visibility: float = 0.45,
    glare_prob: float = 0.80,
    blur_prob: float = 0.35,
    shadow_prob: float = 0.55,
    debug_dir: Path | None = None,
    max_debug: int = 9,
) -> Path:
    probs = scene_probs or {"binder_3x3": 0.60, "tabletop": 0.30, "hard_negative": 0.10}
    p_binder = probs.get("binder_3x3", 0.60)
    p_table = probs.get("tabletop", 0.30)

    rng = random.Random(seed)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    coco: dict[str, Any] = {
        "info": {
            "description": "MTG Synthetic Multi-Card Quad Dataset",
            "corner_order": "0:TL, 1:TR, 2:BR, 3:BL (canonical card frame, short edge 0->1)",
            "min_card_visibility": min_card_visibility,
        },
        "categories": [{"id": 1, "name": "mtg_card"}],
        "images": [],
        "annotations": [],
    }

    debug_scenes: list[SyntheticScene] = []
    ann_id = 1
    counts = {"binder_3x3": 0, "tabletop": 0, "hard_negative": 0}

    for img_id in tqdm(range(1, num_images + 1), desc=f"gen:{out_dir.name}"):
        u = rng.random()
        if u < p_binder:
            scene = generate_binder_scene(
                card_pool,
                rng,
                canvas_size=canvas_size,
                sleeve_prob=sleeve_prob,
                min_card_visibility=min_card_visibility,
                glare_prob=glare_prob,
                blur_prob=blur_prob,
                shadow_prob=shadow_prob,
            )
        elif u < p_binder + p_table:
            scene = generate_tabletop_scene(
                card_pool,
                rng,
                canvas_size=canvas_size,
                sleeve_prob=min(sleeve_prob, 0.65),
                min_card_visibility=min_card_visibility,
                glare_prob=glare_prob * 0.7,
                blur_prob=blur_prob,
                shadow_prob=shadow_prob,
            )
        else:
            scene = generate_hard_negative_scene(
                rng,
                canvas_size=canvas_size,
                blur_prob=blur_prob,
            )

        counts[scene.scene_type] = counts.get(scene.scene_type, 0) + 1
        file_name = f"{img_id:06d}.jpg"
        cv2.imwrite(
            str(images_dir / file_name),
            cv2.cvtColor(scene.image, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )

        coco["images"].append(
            {
                "id": img_id,
                "file_name": file_name,
                "width": canvas_size,
                "height": canvas_size,
                "scene_type": scene.scene_type,
            }
        )

        for inst in scene.instances:
            x1, y1, x2, y2 = [float(v) for v in inst.bbox_xyxy]
            w_box = max(0.0, x2 - x1)
            h_box = max(0.0, y2 - y1)
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [x1, y1, w_box, h_box],
                    "area": w_box * h_box,
                    "iscrowd": 0,
                    "corners": inst.corners.astype(float).tolist(),
                    "visibility": round(inst.visibility, 4),
                    "sleeved": inst.sleeved,
                    "scryfall_id": inst.scryfall_id,
                }
            )
            ann_id += 1

        if debug_dir is not None and len(debug_scenes) < max_debug:
            # Ensure debug grid showcases all 3 scene types cleanly
            debug_scenes.append(scene)
            single_path = debug_dir / f"sample_{len(debug_scenes):02d}_{scene.scene_type}.jpg"
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(single_path), cv2.cvtColor(draw_debug_overlay(scene), cv2.COLOR_RGB2BGR))

    ann_path = out_dir / "annotations.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")

    if debug_dir is not None and debug_scenes:
        save_debug_grid(debug_scenes, debug_dir / "debug_grid.jpg", cols=3)

    print(
        f"[export_coco_quad] {out_dir}: {num_images} imgs, {ann_id - 1} cards, "
        f"scenes={counts} -> {ann_path}"
    )
    return ann_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic MTG COCO-Quad dataset")
    parser.add_argument("--manifest", type=Path, default=Path("raw_images/manifest_arts.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/synthetic_v1"))
    parser.add_argument("--train-count", type=int, default=4000)
    parser.add_argument("--val-count", type=int, default=500)
    parser.add_argument("--calib-count", type=int, default=500)
    parser.add_argument("--canvas-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug-dir", type=Path, default=None)
    args = parser.parse_args()

    pool = load_card_pool(args.manifest)
    if args.train_count > 0:
        generate_split(
            pool,
            args.out_dir / "train",
            num_images=args.train_count,
            seed=args.seed,
            canvas_size=args.canvas_size,
            debug_dir=args.debug_dir,
        )
    if args.val_count > 0:
        generate_split(
            pool,
            args.out_dir / "val",
            num_images=args.val_count,
            seed=args.seed + 10_000,
            canvas_size=args.canvas_size,
        )
    if args.calib_count > 0:
        generate_split(
            pool,
            args.out_dir / "calib",
            num_images=args.calib_count,
            seed=args.seed + 20_000,
            canvas_size=args.canvas_size,
        )


if __name__ == "__main__":
    main()
