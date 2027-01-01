"""Builds `catalog_base.usearch`, `catalog_base.usearch.gz`, and `base_indexed_ids.bin`.

Strict alignment with Phase 1:
- Every vector key is uint32: key = (card_id << 1) | face_index  (0=front, 1=back for DFCs)
- Binary parameters match docs/architecture/embedder-contract.md and Phase 4 Android C++ mmap:
      usearch==2.26.6, ndim=128, metric=cos, dtype=i8, connectivity=16
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tarfile
from collections.abc import Iterable, Iterator, Sized
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import yaml
from tqdm import tqdm
from usearch.index import Index, MetricKind, ScalarKind

EMBEDDING_I8_SCALE = 127.0


def quantize_embedding_i8(vec_f32: np.ndarray, scale: float = EMBEDDING_I8_SCALE) -> np.ndarray:
    """Symmetric float32 -> int8 quantization matching the Phase 4 C++ implementation exactly."""
    return np.clip(np.rint(vec_f32 * scale), -127.0, 127.0).astype(np.int8)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gzip_file(src: Path, dest: Path, level: int = 9) -> tuple[int, str]:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with src.open("rb") as fin, gzip.open(tmp, "wb", compresslevel=level) as fout:
        for chunk in iter(lambda: fin.read(1024 * 1024), b""):
            fout.write(chunk)
    tmp.replace(dest)
    return dest.stat().st_size, sha256_file(dest)


def create_usearch_index(cfg: dict[str, Any] | None = None) -> Index:
    uc = (cfg or {}).get("usearch", {})
    return Index(
        ndim=int(uc.get("ndim", 128)),
        metric=MetricKind.Cos,
        dtype=ScalarKind.I8,
        connectivity=int(uc.get("connectivity", 16)),
        expansion_add=int(uc.get("expansion_add", 128)),
        expansion_search=int(uc.get("expansion_search", 64)),
    )


def preprocess_rgb_to_nchw(rgb: np.ndarray, width: int = 160, height: int = 224) -> np.ndarray:
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    return np.transpose(x, (2, 0, 1))  # [3, H, W]


def _run_onnx_batches(
    sess: ort.InferenceSession,
    in_name: str,
    batch_imgs: list[np.ndarray],
    quant_scale: float,
) -> np.ndarray:
    out_i8 = np.empty((len(batch_imgs), 128), dtype=np.int8)
    for idx, img_nchw in enumerate(batch_imgs):
        emb = sess.run(None, {in_name: img_nchw[None, ...]})[0][0]
        out_i8[idx] = quantize_embedding_i8(emb, scale=quant_scale)
    return out_i8


def count_records_from_shards(shards_dir: Path) -> int:
    total = 0
    for marker in sorted(shards_dir.glob("shard_*.done.json")):
        meta = json.loads(marker.read_text(encoding="utf-8"))
        total += len(meta.get("records", []))
    return total


def iter_records_from_shards(shards_dir: Path) -> Iterator[tuple[int, np.ndarray]]:
    for marker in sorted(shards_dir.glob("shard_*.done.json")):
        meta = json.loads(marker.read_text(encoding="utf-8"))
        tar_path = shards_dir / meta["shard"]
        with tarfile.open(tar_path, "r") as tf:
            members_by_name = {m.name.rstrip("/"): m for m in tf.getmembers()}
            for rec in meta["records"]:
                m = members_by_name.get(rec["member"].rstrip("/"))
                if m is None:
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                arr = np.frombuffer(f.read(), dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                yield int(rec["usearch_key"]), rgb


def build_index_from_records(
    records: Iterable[tuple[int, np.ndarray]],
    onnx_path: Path,
    out_dir: Path,
    cfg: dict[str, Any],
    base_name: str = "catalog_base",
    cutoff_date: str | None = None,
    write_indexed_ids: bool = True,
    total: int | None = None,
) -> dict[str, Any]:
    mc = cfg.get("model", {})
    uc = cfg.get("usearch", {})
    w = int(mc.get("input_width", 160))
    h = int(mc.get("input_height", 224))
    quant_scale = float(uc.get("quant_scale", EMBEDDING_I8_SCALE))

    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / f"{base_name}.usearch"
    index_gz_path = out_dir / f"{base_name}.usearch.gz"

    available = ort.get_available_providers()
    providers = [
        p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available
    ] or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    print(f"[build_index] Providers activos: {sess.get_providers()}", flush=True)
    in_name = sess.get_inputs()[0].name

    if total is None and isinstance(records, Sized):
        total = len(records)

    index = create_usearch_index(cfg)
    keys_added: list[int] = []

    for key, rgb in tqdm(records, total=total, desc=f"index:{base_name}", mininterval=2.0):
        x = preprocess_rgb_to_nchw(rgb, width=w, height=h)
        emb_f32 = sess.run(None, {in_name: x[None, ...]})[0][0]
        emb_i8 = quantize_embedding_i8(emb_f32, scale=quant_scale)
        index.add(int(key), emb_i8)
        keys_added.append(int(key))

    if not keys_added:
        raise RuntimeError("No images were indexed")

    tmp_idx = index_path.with_suffix(".usearch.tmp")
    index.save(str(tmp_idx))
    tmp_idx.replace(index_path)

    gz_size, gz_sha = gzip_file(index_path, index_gz_path, level=9)
    raw_size = index_path.stat().st_size

    ids_bin_path: Path | None = None
    if write_indexed_ids:
        ids_bin_path = out_dir / "base_indexed_ids.bin"
        sorted_keys = np.array(sorted(set(keys_added)), dtype="<u4")
        ids_bin_path.write_bytes(sorted_keys.tobytes())

    meta = {
        "name": base_name,
        "vector_count": len(keys_added),
        "raw_path": str(index_path),
        "gz_path": str(index_gz_path),
        "size_raw_bytes": raw_size,
        "size_gz_bytes": gz_size,
        "sha256_gz": gz_sha,
        "cutoff_date": cutoff_date,
        "indexed_ids_bin": str(ids_bin_path) if ids_bin_path else None,
        "usearch_params": {
            "version": uc.get("version", "2.26.6"),
            "ndim": int(uc.get("ndim", 128)),
            "metric": "cos",
            "dtype": "i8",
            "connectivity": int(uc.get("connectivity", 16)),
            "quant_scale": quant_scale,
        },
    }
    meta_path = out_dir / f"{base_name}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[build_index] {base_name}: {len(keys_added)} vectors, "
        f"raw={raw_size/(1024*1024):.2f} MB, gz={gz_size/(1024*1024):.2f} MB -> {index_gz_path}",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build catalog_base.usearch from tar-shard cache")
    parser.add_argument("--config", type=Path, default=Path("configs/embedder_mobilenetv3.yaml"))
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/index"))
    parser.add_argument("--cutoff-date", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    total = count_records_from_shards(args.shards_dir)
    if total == 0:
        raise RuntimeError(f"No shard images found in {args.shards_dir}")
    print(f"[build_index] Caras encontradas en shards: {total}", flush=True)
    build_index_from_records(
        iter_records_from_shards(args.shards_dir),
        onnx_path=args.onnx,
        out_dir=args.out_dir,
        cfg=cfg,
        base_name="catalog_base",
        cutoff_date=args.cutoff_date,
        write_indexed_ids=True,
        total=total,
    )


if __name__ == "__main__":
    main()
