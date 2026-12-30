"""Evaluation utilities for YOLOX-Quad: mAP@50, Precision, Recall, and Corner NME.

Supports evaluating:
  1. PyTorch model checkpoints (.pt)
  2. Exported ONNX models (.onnx) via onnxruntime
  3. Exported LiteRT INT8 models (.tflite) via ai_edge_litert / tensorflow.lite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import CocoQuadDataset, collate_coco_quad
from .model_yolox_quad import build_model_from_config


def nms_numpy(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.45,
    max_det: int = 20,
) -> np.ndarray:
    """Simple class-agnostic greedy NMS matching the C++ decoder in Phase 4."""
    if len(scores) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes_xyxy[i, 0], boxes_xyxy[order[1:], 0])
        yy1 = np.maximum(boxes_xyxy[i, 1], boxes_xyxy[order[1:], 1])
        xx2 = np.minimum(boxes_xyxy[i, 2], boxes_xyxy[order[1:], 2])
        yy2 = np.minimum(boxes_xyxy[i, 3], boxes_xyxy[order[1:], 3])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_i = max(0.0, boxes_xyxy[i, 2] - boxes_xyxy[i, 0]) * max(0.0, boxes_xyxy[i, 3] - boxes_xyxy[i, 1])
        areas = np.maximum(0.0, boxes_xyxy[order[1:], 2] - boxes_xyxy[order[1:], 0]) * np.maximum(
            0.0, boxes_xyxy[order[1:], 3] - boxes_xyxy[order[1:], 1]
        )
        iou = inter / np.maximum(area_i + areas - inter, 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return np.array(keep, dtype=np.int64)


def decode_and_nms(
    obj_scores: np.ndarray,   # [N, 1] in [0, 1]
    box_quads_px: np.ndarray, # [N, 12] (cx, cy, w, h, x0..y3) in px
    conf_thresh: float = 0.35,
    nms_iou_thresh: float = 0.45,
    max_det: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = obj_scores.reshape(-1)
    mask = scores >= conf_thresh
    if not np.any(mask):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 8), dtype=np.float32),
        )
    s_f = scores[mask]
    bq = box_quads_px[mask]
    cx, cy, w, h = bq[:, 0], bq[:, 1], bq[:, 2], bq[:, 3]
    boxes_xyxy = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=-1)
    quads = bq[:, 4:12]
    keep = nms_numpy(boxes_xyxy, s_f, iou_thresh=nms_iou_thresh, max_det=max_det)
    return boxes_xyxy[keep], s_f[keep], quads[keep]


def _corner_nme(pred_q: np.ndarray, gt_q: np.ndarray, half_turn_invariant: bool = True) -> float:
    """Normalized Mean Corner Error (mean Euclidean corner error / GT diagonal)."""
    p = pred_q.reshape(4, 2)
    g = gt_q.reshape(4, 2)
    diag = float(np.linalg.norm(g[2] - g[0]))
    if diag < 1e-3:
        diag = float(np.linalg.norm(g.max(axis=0) - g.min(axis=0)))
    diag = max(diag, 1.0)

    d_direct = float(np.linalg.norm(p - g, axis=-1).mean() / diag)
    if not half_turn_invariant:
        return d_direct
    g_flip = np.roll(g, shift=2, axis=0)
    d_flip = float(np.linalg.norm(p - g_flip, axis=-1).mean() / diag)
    return min(d_direct, d_flip)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def _iou_matrix(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[..., 0] * wh[..., 1]
    a1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    a2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    return inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1e-6)


def compute_metrics(
    predictions: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ground_truths: list[tuple[np.ndarray, np.ndarray]],
    iou_thresh: float = 0.50,
    half_turn_invariant: bool = True,
) -> dict[str, float]:
    """Computes mAP@50, Precision, Recall, and mean Corner NME across matched detections."""
    all_scores: list[float] = []
    all_tp: list[int] = []
    corner_errors: list[float] = []
    total_gt = 0

    for (p_boxes, p_scores, p_quads), (gt_boxes, gt_quads) in zip(predictions, ground_truths):
        total_gt += len(gt_boxes)
        matched = np.zeros(len(gt_boxes), dtype=bool)
        if len(p_scores) == 0:
            continue

        order = p_scores.argsort()[::-1]
        p_boxes = p_boxes[order]
        p_scores = p_scores[order]
        p_quads = p_quads[order]

        ious = _iou_matrix(p_boxes, gt_boxes) if len(gt_boxes) > 0 else np.zeros((len(p_boxes), 0))
        for j in range(len(p_scores)):
            all_scores.append(float(p_scores[j]))
            if len(gt_boxes) == 0:
                all_tp.append(0)
                continue
            best_g = int(np.argmax(ious[j]))
            best_iou = float(ious[j, best_g])
            if best_iou >= iou_thresh and not matched[best_g]:
                matched[best_g] = True
                all_tp.append(1)
                corner_errors.append(_corner_nme(p_quads[j], gt_quads[best_g], half_turn_invariant))
            else:
                all_tp.append(0)

    if total_gt == 0:
        return {"map50": 0.0, "recall": 0.0, "precision": 0.0, "corner_nme": 1.0, "total_gt": 0.0}
    if not all_scores:
        return {"map50": 0.0, "recall": 0.0, "precision": 0.0, "corner_nme": 1.0, "total_gt": float(total_gt)}

    order = np.argsort(np.array(all_scores))[::-1]
    tp = np.array(all_tp, dtype=np.float32)[order]
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)

    ap = _compute_ap(recalls, precisions)
    return {
        "map50": round(ap, 5),
        "recall": round(float(recalls[-1]), 5),
        "precision": round(float(precisions[-1]), 5),
        "corner_nme": round(float(np.mean(corner_errors)) if corner_errors else 1.0, 5),
        "total_gt": float(total_gt),
    }


@torch.no_grad()
def evaluate_pytorch_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    cfg: dict[str, Any],
) -> dict[str, float]:
    ec = cfg.get("eval", {})
    conf_thresh = float(ec.get("conf_thresh", 0.35))
    nms_iou = float(ec.get("nms_iou_thresh", 0.45))
    max_det = int(ec.get("max_detections", 20))
    half_turn = cfg.get("loss", {}).get("corner_order_mode", "half_turn_invariant") == "half_turn_invariant"

    was_training = model.training
    model.eval()

    preds = []
    gts = []
    for imgs, targets in loader:
        imgs = imgs.to(device)
        obj_l, boxes_px, quads_px = model(imgs)
        scores = torch.sigmoid(obj_l).cpu().numpy()
        bq = torch.cat([boxes_px, quads_px], dim=-1).cpu().numpy()

        for b in range(imgs.shape[0]):
            preds.append(decode_and_nms(scores[b], bq[b], conf_thresh, nms_iou, max_det))
            gts.append((targets[b]["boxes"].numpy(), targets[b]["quads"].numpy()))

    if was_training:
        model.train()
    return compute_metrics(preds, gts, half_turn_invariant=half_turn)


def evaluate_onnx_model(onnx_path: Path, dataset_dir: Path, cfg: dict[str, Any]) -> dict[str, float]:
    import onnxruntime as ort

    input_size = int(cfg.get("model", {}).get("input_size", 512))
    ec = cfg.get("eval", {})
    ds = CocoQuadDataset(dataset_dir, input_size=input_size, augment=False)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    preds = []
    gts = []
    for i in range(len(ds)):
        img_t, target = ds[i]
        x = img_t.unsqueeze(0).numpy()
        obj_scores, box_quads_norm = sess.run(None, {in_name: x})
        preds.append(
            decode_and_nms(
                obj_scores[0],
                box_quads_norm[0] * float(input_size),
                conf_thresh=float(ec.get("conf_thresh", 0.35)),
                nms_iou_thresh=float(ec.get("nms_iou_thresh", 0.45)),
                max_det=int(ec.get("max_detections", 20)),
            )
        )
        gts.append((target["boxes"].numpy(), target["quads"].numpy()))

    return compute_metrics(preds, gts)


def evaluate_tflite_model(tflite_path: Path, dataset_dir: Path, cfg: dict[str, Any]) -> dict[str, float]:
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore

    input_size = int(cfg.get("model", {}).get("input_size", 512))
    ec = cfg.get("eval", {})
    ds = CocoQuadDataset(dataset_dir, input_size=input_size, augment=False)

    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_dets = interpreter.get_output_details()

    def dequant(det: dict[str, Any], raw: np.ndarray) -> np.ndarray:
        scale, zp = det.get("quantization", (0.0, 0))
        if scale and scale > 0.0:
            return (raw.astype(np.float32) - zp) * scale
        return raw.astype(np.float32)

    preds = []
    gts = []
    for i in range(len(ds)):
        img_t, target = ds[i]
        # LiteRT expects NHWC [1, 512, 512, 3]
        x = img_t.permute(1, 2, 0).unsqueeze(0).numpy().astype(np.float32)
        in_scale, in_zp = in_det.get("quantization", (0.0, 0))
        if in_scale and in_scale > 0.0 and in_det["dtype"] in (np.int8, np.uint8):
            q = np.round(x / in_scale + in_zp)
            info = np.iinfo(in_det["dtype"])
            x = np.clip(q, info.min, info.max).astype(in_det["dtype"])

        interpreter.set_tensor(in_det["index"], x)
        interpreter.invoke()

        outs = [dequant(d, interpreter.get_tensor(d["index"])) for d in out_dets]
        # Identify obj_scores (last dim 1) vs box_quads (last dim 12)
        if outs[0].shape[-1] == 1:
            obj_scores, box_quads_norm = outs[0], outs[1]
        else:
            box_quads_norm, obj_scores = outs[0], outs[1]

        preds.append(
            decode_and_nms(
                obj_scores[0],
                box_quads_norm[0] * float(input_size),
                conf_thresh=float(ec.get("conf_thresh", 0.35)),
                nms_iou_thresh=float(ec.get("nms_iou_thresh", 0.45)),
                max_det=int(ec.get("max_detections", 20)),
            )
        )
        gts.append((target["boxes"].numpy(), target["quads"].numpy()))

    return compute_metrics(preds, gts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLOX-Quad (.pt, .onnx, or .tflite)")
    parser.add_argument("--config", type=Path, default=Path("configs/detector_yolox_quad.yaml"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    suffix = args.model.suffix.lower()

    if suffix == ".pt":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model_from_config(cfg).to(device)
        ckpt = torch.load(args.model, map_location=device, weights_only=False)
        state = ckpt.get("ema_state") or ckpt.get("model_state") or ckpt
        model.load_state_dict(state)
        ds = CocoQuadDataset(args.data_dir, input_size=int(cfg["model"]["input_size"]), augment=False)
        loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_coco_quad)
        metrics = evaluate_pytorch_model(model, loader, device, cfg)
    elif suffix == ".onnx":
        metrics = evaluate_onnx_model(args.model, args.data_dir, cfg)
    elif suffix == ".tflite":
        metrics = evaluate_tflite_model(args.model, args.data_dir, cfg)
    else:
        raise ValueError(f"Unsupported model format: {suffix}")

    print(json.dumps(metrics, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
