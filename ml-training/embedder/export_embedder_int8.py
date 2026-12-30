"""Exports MobileNetV3-Large 0.75x embedder to static ONNX and LiteRT INT8 (.tflite).

Enforces docs/architecture/embedder-contract.md:
  - Input:  card_images [1, 3, 224, 160] float32 RGB in [0.0, 1.0] (NHWC in LiteRT)
            ImageNet mean/std normalization is BAKED INSIDE the graph.
  - Output: embedding   [1, 128] float32 L2-normalized unit vector.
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

from .model_mobilenetv3 import EMBEDDING_I8_SCALE, build_embedder_from_config


def export_embedder_onnx(
    cfg: dict[str, Any],
    checkpoint_path: Path | None,
    onnx_out: Path,
    opset: int = 17,
) -> dict[str, Any]:
    mc = cfg.get("model", {})
    h = int(mc.get("input_height", 224))
    w = int(mc.get("input_width", 160))
    emb_dim = int(mc.get("embedding_dim", 128))

    model = build_embedder_from_config(cfg)
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("model_state", ckpt))
    model.eval()

    dummy = torch.rand(1, 3, h, w, dtype=torch.float32)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "input_names": ["card_images"],
        "output_names": ["embedding"],
        "opset_version": opset,
        "do_constant_folding": True,
        "dynamic_axes": None,
    }
    try:
        torch.onnx.export(model, dummy, str(onnx_out), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_out), **export_kwargs)

    onnx_model = onnx.load(str(onnx_out))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_emb = model(dummy).numpy()
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    ort_emb = sess.run(None, {"card_images": dummy.numpy()})[0]

    max_diff = float(np.max(np.abs(pt_emb - ort_emb)))
    l2_norm = float(np.linalg.norm(ort_emb[0]))

    meta = {
        "contract_version": 1,
        "model_version": f"mobilenetv3_l{int(round(float(mc.get('width_mult', 0.75)) * 100)):03d}_{w}x{h}_i8_v1",
        "input": {
            "name": "card_images",
            "shape_nchw": [1, 3, h, w],
            "shape_nhwc": [1, h, w, 3],
            "color_space": "RGB",
            "range": "[0.0, 1.0]",
            "imagenet_normalization_baked": True,
        },
        "output": {
            "name": "embedding",
            "shape": [1, emb_dim],
            "l2_normalized": True,
            "usearch_i8_scale": EMBEDDING_I8_SCALE,
        },
        "usearch": cfg.get("usearch", {}),
        "onnx_path": str(onnx_out),
        "onnx_size_mb": round(onnx_out.stat().st_size / (1024 * 1024), 3),
        "parity_max_diff": max_diff,
        "sample_l2_norm": round(l2_norm, 6),
    }
    meta_path = onnx_out.with_name("embedder_metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[export_embedder_onnx] OK {onnx_out} ({meta['onnx_size_mb']} MB), "
        f"parity_diff={max_diff:.2e}, l2_norm={l2_norm:.6f} -> {meta_path}"
    )
    return meta


def export_embedder_tflite_int8(
    onnx_path: Path,
    out_dir: Path,
    calib_images_dir: Path,
    width: int = 160,
    height: int = 224,
    max_calib: int = 500,
) -> Path:
    """Converts static embedder ONNX -> INT8 LiteRT (.tflite) via onnx2tf (run in Colab/Linux)."""
    files = sorted(list(calib_images_dir.glob("*.jpg")) + list(calib_images_dir.glob("*.png")))[:max_calib]
    if not files:
        raise FileNotFoundError(f"No calibration images in {calib_images_dir}")

    samples = []
    for p in files:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        samples.append(rgb.astype(np.float32) / 255.0)
    calib_npy = out_dir / "embedder_calib_nhwc.npy"
    calib_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(calib_npy, np.stack(samples, axis=0))

    t_out = out_dir / "onnx2tf_embedder"
    t_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "onnx2tf",
        "-i", str(onnx_path),
        "-o", str(t_out),
        "-oiqt",
        "-cind", "card_images", str(calib_npy), "[[[[0.0,0.0,0.0]]]]", "[[[[1.0,1.0,1.0]]]]",
        "-qt", "per-tensor",
    ]
    subprocess.run(cmd, check=True)
    cands = sorted(t_out.glob("*_full_integer_quant.tflite")) or sorted(t_out.glob("*_integer_quant.tflite"))
    if not cands:
        raise FileNotFoundError(f"No INT8 .tflite generated in {t_out}")
    final_path = out_dir / "embedder_mobilenetv3_int8.tflite"
    final_path.write_bytes(cands[0].read_bytes())
    print(f"[export_embedder_tflite] OK {final_path} ({final_path.stat().st_size / (1024*1024):.2f} MB)")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MobileNetV3 embedder to ONNX / LiteRT INT8")
    parser.add_argument("--config", type=Path, default=Path("configs/embedder_mobilenetv3.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/embedder_export"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--export-tflite", action="store_true")
    parser.add_argument("--calib-dir", type=Path, default=Path("raw_images"))
    parser.add_argument("--max-calib", type=int, default=500)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    onnx_path = args.out_dir / "embedder_mobilenetv3.onnx"
    export_embedder_onnx(cfg, args.checkpoint, onnx_path, opset=args.opset)
    if args.export_tflite:
        export_embedder_tflite_int8(
            onnx_path,
            args.out_dir,
            args.calib_dir,
            width=int(cfg["model"]["input_width"]),
            height=int(cfg["model"]["input_height"]),
            max_calib=args.max_calib,
        )


if __name__ == "__main__":
    main()
