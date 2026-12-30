"""PyTorch Dataset loader for COCO-Quad synthetic and real annotated photos."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def letterbox_rgb(
    img: np.ndarray,
    target_size: int = 512,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, float, float]:
    """Letterboxes RGB image preserving aspect ratio (matches LiteRT/C++ Phase 4 contract)."""
    h, w = img.shape[:2]
    scale = min(target_size / float(w), target_size / float(h))
    nw = int(round(w * scale))
    nh = int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_size, target_size, 3), pad_color, dtype=np.uint8)
    pad_x = (target_size - nw) * 0.5
    pad_y = (target_size - nh) * 0.5
    x0 = int(round(pad_x))
    y0 = int(round(pad_y))
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas, scale, float(x0), float(y0)


class CocoQuadDataset(Dataset):
    """Loads COCO-Quad annotations with optional horizontal flip preserving CW corner order."""

    def __init__(
        self,
        split_dir: Path,
        input_size: int = 512,
        augment: bool = False,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.images_dir = self.split_dir / "images"
        self.input_size = input_size
        self.augment = augment

        ann_path = self.split_dir / "annotations.json"
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        self.images: list[dict[str, Any]] = data["images"]

        self.anns_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in data.get("annotations", []):
            self.anns_by_image.setdefault(ann["image_id"], []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        img_info = self.images[idx]
        img_path = self.images_dir / img_info["file_name"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        rgb, scale, pad_x, pad_y = letterbox_rgb(rgb, target_size=self.input_size)

        anns = self.anns_by_image.get(img_info["id"], [])
        boxes: list[list[float]] = []
        quads: list[np.ndarray] = []

        for ann in anns:
            bx, by, bw, bh = ann["bbox"]
            x1 = bx * scale + pad_x
            y1 = by * scale + pad_y
            x2 = (bx + bw) * scale + pad_x
            y2 = (by + bh) * scale + pad_y
            if x2 - x1 < 4.0 or y2 - y1 < 4.0:
                continue
            pts = np.array(ann["corners"], dtype=np.float32) * scale
            pts[:, 0] += pad_x
            pts[:, 1] += pad_y
            boxes.append([x1, y1, x2, y2])
            quads.append(pts)

        if self.augment:
            # Horizontal flip keeps short edges 0->1 and 2->3 and clockwise winding: [0,1,2,3] -> [1,0,3,2]
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                w = float(self.input_size)
                new_boxes = []
                new_quads = []
                for b, q in zip(boxes, quads):
                    new_boxes.append([w - b[2], b[1], w - b[0], b[3]])
                    qf = q.copy()
                    qf[:, 0] = w - qf[:, 0]
                    qf = qf[[1, 0, 3, 2]]
                    new_quads.append(qf)
                boxes, quads = new_boxes, new_quads

            # Mild HSV jitter
            if random.random() < 0.6:
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0, 255)
                hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.85, 1.15), 0, 255)
                rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            quads_t = torch.tensor(np.stack(quads).reshape(-1, 8), dtype=torch.float32)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            quads_t = torch.zeros((0, 8), dtype=torch.float32)

        return img_tensor, {
            "boxes": boxes_t,
            "quads": quads_t,
            "image_id": torch.tensor([img_info["id"]], dtype=torch.long),
        }


def collate_coco_quad(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets
