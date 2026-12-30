"""Simple OpenCV 4-corner annotation tool for real MTG binder/tabletop validation photos.

Usage:
  python tools/annotate_real_photos.py --images-dir datasets/real_val/raw --out-dir datasets/real_val

Controls:
  - Left-click 4 corners per card in clockwise order: 0:TL -> 1:TR -> 2:BR -> 3:BL
    (short edge 0->1, long edge 1->2). After the 4th click, the card quad is saved.
  - 'z' : Undo last corner click (or last completed card if 0 clicks pending)
  - 'n' : Save current photo (allows 0 cards for hard negatives like empty playmats!) & go next
  - 's' : Skip photo without saving
  - 'q' : Save progress and quit (auto-resumes on next run!)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CORNER_COLORS = [(0, 0, 255), (0, 220, 0), (255, 160, 0), (0, 220, 255)]
CORNER_NAMES = ["0:TL", "1:TR", "2:BR", "3:BL"]


def load_or_init_coco(ann_path: Path) -> dict[str, Any]:
    if ann_path.exists():
        return json.loads(ann_path.read_text(encoding="utf-8"))
    return {
        "info": {
            "description": "Real Android phone MTG binder/tabletop validation set",
            "corner_order": "0:TL, 1:TR, 2:BR, 3:BL (clockwise, short edge 0->1)",
        },
        "categories": [{"id": 1, "name": "mtg_card"}],
        "images": [],
        "annotations": [],
    }


def save_coco(coco: dict[str, Any], ann_path: Path) -> None:
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ann_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(coco, indent=2) + "\n", encoding="utf-8")
    tmp.replace(ann_path)


def annotate(images_dir: Path, out_dir: Path, max_display_px: int = 1000) -> None:
    out_images = out_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    ann_path = out_dir / "annotations.json"

    coco = load_or_init_coco(ann_path)
    done_names = {img["file_name"] for img in coco["images"]}
    next_img_id = max([img["id"] for img in coco["images"]], default=0) + 1
    next_ann_id = max([ann["id"] for ann in coco["annotations"]], default=0) + 1

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    photos = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in exts and p.name not in done_names])
    if not photos:
        print(f"[annotate] no unannotated photos left in {images_dir} (total done: {len(done_names)})")
        return

    print(f"[annotate] {len(photos)} photos to annotate ({len(done_names)} already saved).")
    win_name = "MTG 4-Corner Annotator (click 0:TL 1:TR 2:BR 3:BL | z=undo | n=next/save | s=skip | q=quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    for photo_idx, photo_path in enumerate(photos, start=1):
        bgr = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[annotate] warning: cannot read {photo_path}, skipping")
            continue
        orig_h, orig_w = bgr.shape[:2]
        scale = min(1.0, max_display_px / float(max(orig_w, orig_h)))
        disp = cv2.resize(bgr, (int(round(orig_w * scale)), int(round(orig_h * scale)))) if scale < 1.0 else bgr.copy()

        completed_quads: list[list[list[float]]] = []
        current_pts: list[list[float]] = []

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            ox = float(x) / scale
            oy = float(y) / scale
            current_pts.append([ox, oy])
            if len(current_pts) == 4:
                completed_quads.append(current_pts.copy())
                current_pts.clear()

        cv2.setMouseCallback(win_name, on_mouse)

        action = "next"
        while True:
            canvas = disp.copy()
            status = (
                f"[{photo_idx}/{len(photos)}] {photo_path.name} | "
                f"cards={len(completed_quads)} | next={CORNER_NAMES[len(current_pts)]}"
            )
            cv2.putText(canvas, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

            for quad in completed_quads:
                pts_d = np.array([[p[0] * scale, p[1] * scale] for p in quad], dtype=np.int32)
                cv2.polylines(canvas, [pts_d], True, (0, 255, 160), 2, cv2.LINE_AA)
                for i in range(4):
                    cv2.circle(canvas, tuple(pts_d[i]), 5, CORNER_COLORS[i], -1)
                    cv2.putText(canvas, str(i), (pts_d[i][0] + 6, pts_d[i][1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CORNER_COLORS[i], 2)

            for i, p in enumerate(current_pts):
                px, py = int(round(p[0] * scale)), int(round(p[1] * scale))
                cv2.circle(canvas, (px, py), 6, CORNER_COLORS[i], -1)
                cv2.putText(canvas, CORNER_NAMES[i], (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, CORNER_COLORS[i], 2)

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("z"):
                if current_pts:
                    current_pts.pop()
                elif completed_quads:
                    completed_quads.pop()
            elif key in (ord("n"), 13, 32):  # n / Enter / Space
                action = "next"
                break
            elif key == ord("s"):
                action = "skip"
                break
            elif key == ord("q"):
                action = "quit"
                break

        if action == "quit":
            save_coco(coco, ann_path)
            print(f"[annotate] saved progress -> {ann_path}")
            break
        if action == "skip":
            continue

        # Save photo copy into out_dir/images/ and append annotations
        dest_img = out_images / photo_path.name
        if photo_path.resolve() != dest_img.resolve():
            shutil.copy2(photo_path, dest_img)

        coco["images"].append(
            {
                "id": next_img_id,
                "file_name": photo_path.name,
                "width": orig_w,
                "height": orig_h,
                "scene_type": "real_val" if completed_quads else "real_hard_negative",
            }
        )
        for quad in completed_quads:
            pts_np = np.array(quad, dtype=np.float32)
            x1 = float(np.clip(pts_np[:, 0].min(), 0, orig_w))
            y1 = float(np.clip(pts_np[:, 1].min(), 0, orig_h))
            x2 = float(np.clip(pts_np[:, 0].max(), 0, orig_w))
            y2 = float(np.clip(pts_np[:, 1].max(), 0, orig_h))
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            coco["annotations"].append(
                {
                    "id": next_ann_id,
                    "image_id": next_img_id,
                    "category_id": 1,
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                    "corners": quad,
                    "visibility": 1.0,
                }
            )
            next_ann_id += 1
        next_img_id += 1
        save_coco(coco, ann_path)
        print(f"[annotate] saved {photo_path.name} ({len(completed_quads)} cards)")

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate real MTG photos with 4-corner quads")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/real_val"))
    parser.add_argument("--max-display-px", type=int, default=1000)
    args = parser.parse_args()
    annotate(args.images_dir, args.out_dir, max_display_px=args.max_display_px)


if __name__ == "__main__":
    main()
