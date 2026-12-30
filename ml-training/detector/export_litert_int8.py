"""Exports YOLOX-Quad from PyTorch -> static ONNX -> LiteRT INT8 (.tflite).

Enforces the tensor contract documented in docs/architecture/detector-contract.md:
  - Input:  images     [1, 3, 512, 512] float32 RGB / 255.0 (NHWC in LiteRT)
  - Output: obj_scores [1, 5376, 1]     in [0, 1]
            box_quads  [1, 5376, 12]    [cx, cy, w, h, x0..y3] / 512.0

Also runs numerical parity check (PyTorch vs ONNXRuntime) and emits detector_metadata.json.
LiteRT INT8 conversion via onnx2tf is run in Colab/Linux with a representative calibration set.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml

from .dataset import letterbox_rgb
from .model_yolox_quad import YOLOXQuadExportWrapper, build_model_from_config


def export_onnx(
    cfg: dict[str, Any],
    checkpoint_path: Path | None,
    onnx_out: Path,
    opset: int = 17,
) -> dict[str, Any]:
    input_size = int(cfg.get("model", {}).get("input_size", 512))
    model = build_model_from_config(cfg)
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt.get("ema_state") or ckpt.get("model_state") or ckpt
        model.load_state_dict(state)
    model.eval()

    wrapper = YOLOXQuadExportWrapper(model).eval()
    dummy = torch.rand(1, 3, input_size, input_size, dtype=torch.float32)

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    # Force legacy TorchScript ONNX exporter when dynamo=False is supported (cleanest ops for onnx2tf/LiteRT)
    export_kwargs: dict[str, Any] = {
        "input_names": ["images"],
        "output_names": ["obj_scores", "box_quads"],
        "opset_version": opset,
        "do_constant_folding": True,
        "dynamic_axes": None,
    }
    try:
        torch.onnx.export(wrapper, dummy, str(onnx_out), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(onnx_out), **export_kwargs)

    # Validate ONNX graph structure
    onnx_model = onnx.load(str(onnx_out))
    onnx.checker.check_model(onnx_model)

    # Verify numerical parity between PyTorch and ONNXRuntime
    with torch.no_grad():
        pt_obj, pt_bq = wrapper(dummy)
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    ort_obj, ort_bq = sess.run(None, {"images": dummy.numpy()})

    max_diff_obj = float(np.max(np.abs(pt_obj.numpy() - ort_obj)))
    max_diff_bq = float(np.max(np.abs(pt_bq.numpy() - ort_bq)))
    num_anchors = int(pt_obj.shape[1])

    meta = {
        "contract_version": 1,
        "model_variant": cfg.get("model", {}).get("variant", "tiny"),
        "backbone": cfg.get("model", {}).get("backbone", "cspdarknet"),
        "input": {
            "name": "images",
            "shape_nchw": [1, 3, input_size, input_size],
            "shape_nhwc": [1, input_size, input_size, 3],
            "color_space": "RGB",
            "normalization": "pixel / 255.0",
            "letterbox_pad_rgb": [114, 114, 114],
        },
        "outputs": [
            {"name": "obj_scores", "shape": [1, num_anchors, 1], "meaning": "sigmoid(obj)"},
            {
                "name": "box_quads",
                "shape": [1, num_anchors, 12],
                "meaning": "[cx, cy, w, h, x0, y0, x1, y1, x2, y2, x3, y3] / input_size",
            },
        ],
        "strides": list(cfg.get("model", {}).get("strides", [8, 16, 32])),
        "corner_order": "0:TL, 1:TR, 2:BR, 3:BL (CW, short edge 0->1)",
        "corner_order_mode": cfg.get("loss", {}).get("corner_order_mode", "half_turn_invariant"),
        "onnx_path": str(onnx_out),
        "onnx_size_mb": round(onnx_out.stat().st_size / (1024 * 1024), 3),
        "parity_max_diff_obj": max_diff_obj,
        "parity_max_diff_box_quad": max_diff_bq,
    }
    meta_path = onnx_out.with_name("detector_metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[export_onnx] OK {onnx_out} ({meta['onnx_size_mb']} MB), "
        f"parity_diff=(obj:{max_diff_obj:.2e}, bq:{max_diff_bq:.2e}) -> {meta_path}"
    )
    return meta


def build_calibration_npy(
    calib_dir: Path,
    out_npy: Path,
    input_size: int = 512,
    max_samples: int = 500,
) -> Path:
    """Packs representative RGB NHWC float32 [0,1] samples for onnx2tf INT8 calibration."""
    img_dir = calib_dir / "images" if (calib_dir / "images").exists() else calib_dir
    files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))[:max_samples]
    if not files:
        raise FileNotFoundError(f"No calibration images found in {img_dir}")

    samples = []
    for p in files:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lb, _, _, _ = letterbox_rgb(rgb, target_size=input_size)
        samples.append(lb.astype(np.float32) / 255.0)

    arr = np.stack(samples, axis=0)  # [M, H, W, 3] NHWC float32 in [0, 1]
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, arr)
    print(f"[export_tflite] saved calibration tensor {arr.shape} -> {out_npy}")
    return out_npy


def export_tflite_int8(
    onnx_path: Path,
    out_dir: Path,
    calib_dir: Path,
    input_size: int = 512,
    max_calib: int = 500,
) -> Path:
    """Converts static ONNX -> full-integer INT8 LiteRT (.tflite) via onnx2tf (run on Colab/Linux)."""
    calib_npy = build_calibration_npy(
        calib_dir, out_dir / "calib_nhwc.npy", input_size=input_size, max_samples=max_calib
    )
    tflite_out_dir = out_dir / "onnx2tf_out"
    tflite_out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "onnx2tf",
        "-i",
        str(onnx_path),
        "-o",
        str(tflite_out_dir),
        "-oiqt",
        "-cind",
        "images",
        str(calib_npy),
        "[[[[0.0,0.0,0.0]]]]",
        "[[[[1.0,1.0,1.0]]]]",
        "-qt",
        "per-tensor",
    ]
    print("[export_tflite] running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Pick generated full integer quant model
    candidates = sorted(tflite_out_dir.glob("*_full_integer_quant.tflite"))
    if not candidates:
        candidates = sorted(tflite_out_dir.glob("*_integer_quant.tflite"))
    if not candidates:
        raise FileNotFoundError(f"onnx2tf completed but no INT8 .tflite found under {tflite_out_dir}")

    final_path = out_dir / "detector_yolox_quad_int8.tflite"
    final_path.write_bytes(candidates[0].read_bytes())
    size_mb = final_path.stat().st_size / (1024 * 1024)
    print(f"[export_tflite] OK {final_path} ({size_mb:.2f} MB)")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOX-Quad to ONNX and LiteRT INT8")
    parser.add_argument("--config", type=Path, default=Path("configs/detector_yolox_quad.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to best.pt (omit for untrained smoke test)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/export"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--export-tflite", action="store_true", help="Also run onnx2tf INT8 conversion (Colab/Linux)")
    parser.add_argument("--calib-dir", type=Path, default=Path("datasets/synthetic_v1/calib"))
    parser.add_argument("--max-calib", type=int, default=500)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    onnx_path = args.out_dir / "detector_yolox_quad.onnx"
    export_onnx(cfg, args.checkpoint, onnx_path, opset=args.opset)

    if args.export_tflite:
        export_tflite_int8(
            onnx_path=onnx_path,
            out_dir=args.out_dir,
            calib_dir=args.calib_dir,
            input_size=int(cfg["model"]["input_size"]),
            max_calib=args.max_calib,
        )


if __name__ == "__main__":
    main()
