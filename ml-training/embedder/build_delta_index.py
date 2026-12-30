"""Weekly incremental delta index builder (`catalog_delta.usearch.gz`).

Compares current Scryfall default_cards + id_registry.tsv.gz against `base_indexed_ids.bin`
and `base_cutoff_date`, downloads ONLY newly added card faces, runs CPU ONNX inference,
writes `catalog_delta.usearch.gz`, and updates ONLY `vector_index.delta` inside `manifest.json`
without ever modifying `catalog_base.usearch.gz`.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .build_catalog_index import build_index_from_records
from .card_cache import _fetch_and_resize_jpeg, extract_catalog_faces, load_id_registry_gz


def load_base_indexed_keys(ids_bin_path: Path | None) -> set[int]:
    if ids_bin_path is None or not ids_bin_path.exists():
        return set()
    arr = np.fromfile(str(ids_bin_path), dtype="<u4")
    return set(int(k) for k in arr.tolist())


def update_manifest_delta(
    manifest_path: Path,
    delta_meta: dict[str, Any],
    model_version: str,
    release_base_url: str,
    version_tag: str,
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    url = f"{release_base_url.rstrip('/')}/releases/download/data-latest/catalog_delta.usearch.gz"
    vi = manifest.get("vector_index") or {
        "embedder_model_version": model_version,
        "base": None,
        "delta": None,
    }
    vi["embedder_model_version"] = model_version
    vi["delta"] = {
        "version": version_tag,
        "url": url,
        "sha256_gz": delta_meta["sha256_gz"],
        "size_gz_bytes": delta_meta["size_gz_bytes"],
        "vector_count": delta_meta["vector_count"],
    }
    manifest["vector_index"] = vi
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    print(f"[build_delta] updated manifest vector_index.delta -> {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build weekly catalog_delta.usearch.gz for newly released cards")
    parser.add_argument("--config", type=Path, default=Path("configs/embedder_mobilenetv3.yaml"))
    parser.add_argument("--bulk", type=Path, required=True, help="scryfall_default_cards.jsonl.gz")
    parser.add_argument("--registry", type=Path, required=True, help="id_registry.tsv.gz")
    parser.add_argument("--base-ids", type=Path, default=None, help="base_indexed_ids.bin")
    parser.add_argument("--base-cutoff-date", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/delta"))
    parser.add_argument("--manifest", type=Path, default=None, help="Optional manifest.json to patch delta block")
    parser.add_argument("--release-base-url", type=str, default="https://github.com/OWNER/mtg-scanner")
    parser.add_argument("--model-version", type=str, default="mobilenetv3_l075_160x224_i8_v1")
    parser.add_argument("--max-new", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    id_map = load_id_registry_gz(args.registry)
    exclude_keys = load_base_indexed_keys(args.base_ids)

    faces = extract_catalog_faces(
        args.bulk,
        id_map,
        only_after_date=args.base_cutoff_date,
        exclude_keys=exclude_keys,
        max_cards=args.max_new,
    )
    print(f"[build_delta] found {len(faces)} new card faces (base_excluded={len(exclude_keys)})")

    if not faces:
        print("[build_delta] no new cards to index; exiting cleanly.")
        return

    records: list[tuple[int, np.ndarray]] = []
    for rec in faces:
        try:
            jpeg_bytes = _fetch_and_resize_jpeg(rec["image_url"], width=192, height=268, quality=90, delay_sec=0.06)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[build_delta] skipped key={rec['usearch_key']} ({rec['name']}): {exc}")
            continue
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        records.append((int(rec["usearch_key"]), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    meta = build_index_from_records(
        records,
        onnx_path=args.onnx,
        out_dir=args.out_dir,
        cfg=cfg,
        base_name="catalog_delta",
        cutoff_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        write_indexed_ids=False,
    )

    if args.manifest and args.manifest.exists():
        version_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        update_manifest_delta(
            args.manifest,
            meta,
            model_version=args.model_version,
            release_base_url=args.release_base_url,
            version_tag=version_tag,
        )


if __name__ == "__main__":
    main()
