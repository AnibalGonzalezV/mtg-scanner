"""End-to-end Phase 2 + Phase 3 + Phase 1 benchmark script.

Chains the exact on-device architecture:
  Image -> Phase 2 ONNX (YOLOX-Quad) -> Perspective Warp (160x224)
        -> Phase 3 ONNX (MobileNetV3-L0.75, in-graph norm) -> int8 (scale=127.0)
        -> Dual USearch mmap (catalog_base + catalog_delta, with 180-deg fallback if cos_sim < 0.62)
        -> Phase 1 prices.sqlite lookup (JOIN sets, JOIN artists)

Supports `--use-gt-quads` so the embedding + USearch + SQLite chain can also be benchmarked
before the detector finishes full GPU training in Colab.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import yaml
from usearch.index import Index

from detector.dataset import letterbox_rgb
from detector.eval_detector import decode_and_nms
from .model_mobilenetv3 import EMBEDDING_I8_SCALE, quantize_embedding_i8


def warp_card_quad(
    img_rgb: np.ndarray,
    corners: np.ndarray,
    out_w: int = 160,
    out_h: int = 224,
) -> np.ndarray:
    src = corners.reshape(4, 2).astype(np.float32)
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_rgb, H, (out_w, out_h), flags=cv2.INTER_LINEAR)


class DualUSearchStore:
    """Zero-copy mmap dual index matching Phase 4 C++ VectorStore (Base + Delta)."""

    def __init__(self, base_path: Path, delta_path: Path | None = None) -> None:
        self.base = Index.restore(str(base_path), view=True)
        self.delta = Index.restore(str(delta_path), view=True) if (delta_path and delta_path.exists()) else None

    def search_topk(self, query_i8: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
        """Returns list of (usearch_key, cosine_similarity) sorted by descending similarity."""
        candidates: list[tuple[int, float]] = []
        m_base = self.base.search(query_i8, k)
        for key, dist in zip(m_base.keys.tolist(), m_base.distances.tolist()):
            candidates.append((int(key), float(1.0 - dist)))
        if self.delta is not None and len(self.delta) > 0:
            m_delta = self.delta.search(query_i8, k)
            for key, dist in zip(m_delta.keys.tolist(), m_delta.distances.tolist()):
                candidates.append((int(key), float(1.0 - dist)))
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:k]


def lookup_card_prices(conn: sqlite3.Connection, card_ids: list[int]) -> dict[int, dict[str, Any]]:
    if not card_ids:
        return {}
    placeholders = ",".join("?" for _ in card_ids)
    rows = conn.execute(
        f"""
        SELECT c.id, c.name, s.code, a.name, c.default_finish,
               c.price_normal_cents, c.price_foil_cents, c.buylist_normal_cents
        FROM cards c
        JOIN sets s ON s.id = c.set_id
        JOIN artists a ON a.id = c.artist_id
        WHERE c.id IN ({placeholders})
        """,
        card_ids,
    ).fetchall()
    return {
        int(r[0]): {
            "id": int(r[0]),
            "name": r[1],
            "set_code": r[2],
            "artist": r[3],
            "default_finish": r[4],
            "price_normal_cents": r[5],
            "price_foil_cents": r[6],
            "buylist_normal_cents": r[7],
        }
        for r in rows
    }


def run_benchmark(
    data_dir: Path,
    detector_onnx: Path,
    embedder_onnx: Path,
    base_index_path: Path,
    delta_index_path: Path | None,
    sqlite_path: Path,
    cfg: dict[str, Any],
    use_gt_quads: bool = False,
    conf_thresh: float = 0.35,
    max_images: int | None = None,
) -> dict[str, Any]:
    bc = cfg.get("benchmark", {})
    rot180_thresh = float(bc.get("rotate_180_sim_threshold", 0.62))
    quant_scale = float(cfg.get("usearch", {}).get("quant_scale", EMBEDDING_I8_SCALE))

    det_sess = ort.InferenceSession(str(detector_onnx), providers=["CPUExecutionProvider"])
    det_in = det_sess.get_inputs()[0].name
    emb_sess = ort.InferenceSession(str(embedder_onnx), providers=["CPUExecutionProvider"])
    emb_in = emb_sess.get_inputs()[0].name

    store = DualUSearchStore(base_index_path, delta_index_path)
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)

    ann = json.loads((data_dir / "annotations.json").read_text(encoding="utf-8"))
    images = ann["images"][:max_images] if max_images else ann["images"]
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in ann.get("annotations", []):
        anns_by_img.setdefault(a["image_id"], []).append(a)

    # Preload scryfall_id -> card_id mapping from sqlite for accuracy checking
    import uuid as _uuid

    sid_to_card_id: dict[str, int] = {}
    for cid, sid_blob in conn.execute("SELECT id, scryfall_id FROM cards"):
        sid_str = str(_uuid.UUID(bytes=bytes(sid_blob))) if isinstance(sid_blob, (bytes, bytearray)) else str(sid_blob).lower()
        sid_to_card_id[sid_str] = int(cid)

    det_times_ms: list[float] = []
    emb_times_ms: list[float] = []
    ann_times_ms: list[float] = []
    top1_hits = 0
    top3_hits = 0
    rot180_retries = 0
    evaluated = 0
    sample_matches: list[dict[str, Any]] = []

    try:
        for img_info in images:
            img_path = data_dir / "images" / img_info["file_name"]
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            # Stage 1: Detector ONNX (always timed to validate full chain!)
            lb, scale, pad_x, pad_y = letterbox_rgb(rgb, target_size=512)
            det_x = np.transpose(lb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
            t0 = time.perf_counter()
            obj_scores, box_quads_norm = det_sess.run(None, {det_in: det_x})
            det_times_ms.append((time.perf_counter() - t0) * 1000.0)

            gt_anns = anns_by_img.get(img_info["id"], [])
            if use_gt_quads:
                quads_to_query = [(np.array(a["corners"], dtype=np.float32), a.get("scryfall_id")) for a in gt_anns]
            else:
                _, _, det_quads = decode_and_nms(obj_scores[0], box_quads_norm[0] * 512.0, conf_thresh=conf_thresh)
                quads_to_query = []
                for q in det_quads:
                    pts = q.reshape(4, 2).copy()
                    pts[:, 0] = (pts[:, 0] - pad_x) / scale
                    pts[:, 1] = (pts[:, 1] - pad_y) / scale
                    quads_to_query.append((pts, None))

            matched_card_ids: list[int] = []
            for corners, gt_sid in quads_to_query:
                warp = warp_card_quad(rgb, corners, out_w=160, out_h=224)
                ex = np.transpose(warp.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

                t1 = time.perf_counter()
                emb_f32 = emb_sess.run(None, {emb_in: ex})[0][0]
                emb_i8 = quantize_embedding_i8(emb_f32, scale=quant_scale)
                emb_times_ms.append((time.perf_counter() - t1) * 1000.0)

                t2 = time.perf_counter()
                topk = store.search_topk(emb_i8, k=3)
                ann_times_ms.append((time.perf_counter() - t2) * 1000.0)

                # Fallback 180-deg check if Top-1 cosine similarity < 0.62
                if topk and topk[0][1] < rot180_thresh:
                    rot180_retries += 1
                    warp180 = cv2.rotate(warp, cv2.ROTATE_180)
                    ex180 = np.transpose(warp180.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
                    emb180_i8 = quantize_embedding_i8(emb_sess.run(None, {emb_in: ex180})[0][0], scale=quant_scale)
                    topk180 = store.search_topk(emb180_i8, k=3)
                    if topk180 and topk180[0][1] > topk[0][1]:
                        topk = topk180

                if not topk:
                    continue
                pred_ids = [key >> 1 for key, _ in topk]
                matched_card_ids.append(pred_ids[0])

                if gt_sid is not None:
                    gt_cid = sid_to_card_id.get(str(gt_sid).lower())
                    if gt_cid is not None:
                        evaluated += 1
                        if pred_ids[0] == gt_cid:
                            top1_hits += 1
                        if gt_cid in pred_ids:
                            top3_hits += 1

                if len(sample_matches) < 5:
                    sample_matches.append(
                        {"pred_card_id": pred_ids[0], "face": topk[0][0] & 1, "cos_sim": round(topk[0][1], 4), "gt_sid": gt_sid}
                    )

            price_rows = lookup_card_prices(conn, list(set(matched_card_ids)))
            for sm in sample_matches:
                if "price_info" not in sm and sm["pred_card_id"] in price_rows:
                    sm["price_info"] = price_rows[sm["pred_card_id"]]
    finally:
        conn.close()

    report = {
        "mode": "gt_quads" if use_gt_quads else "full_e2e_detector",
        "images": len(images),
        "cards_evaluated": evaluated,
        "top1_acc": round(top1_hits / evaluated, 4) if evaluated else None,
        "top3_acc": round(top3_hits / evaluated, 4) if evaluated else None,
        "rot180_retries": rot180_retries,
        "latency_ms_cpu": {
            "detector_median": round(float(np.median(det_times_ms)), 2) if det_times_ms else 0.0,
            "embedder_median": round(float(np.median(emb_times_ms)), 2) if emb_times_ms else 0.0,
            "usearch_median": round(float(np.median(ann_times_ms)), 3) if ann_times_ms else 0.0,
        },
        "sample_matches": sample_matches,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 2 + Phase 3 + Phase 1 end-to-end")
    parser.add_argument("--config", type=Path, default=Path("configs/embedder_mobilenetv3.yaml"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--detector-onnx", type=Path, required=True)
    parser.add_argument("--embedder-onnx", type=Path, required=True)
    parser.add_argument("--base-index", type=Path, required=True)
    parser.add_argument("--delta-index", type=Path, default=None)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--use-gt-quads", action="store_true")
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = run_benchmark(
        data_dir=args.data_dir,
        detector_onnx=args.detector_onnx,
        embedder_onnx=args.embedder_onnx,
        base_index_path=args.base_index,
        delta_index_path=args.delta_index,
        sqlite_path=args.sqlite,
        cfg=cfg,
        use_gt_quads=args.use_gt_quads,
        max_images=args.max_images,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
