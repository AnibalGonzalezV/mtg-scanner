"""Streaming Scryfall card image cache for ~111k cards (resumable tar shards @ 192x268 JPEG q90).

Key design points:
  - Reads image URLs DIRECTLY from `default_cards.jsonl.gz` (ZERO calls to api.scryfall.com;
    only CDN downloads from cards.scryfall.io with respectful User-Agent and delay).
  - Resizes on the fly to 192x268 JPEG quality=90 (~12-15 KB/card => ~1.5-1.8 GB total on Drive!).
  - Maps every card face to the immutable Phase 1 ID from `id_registry.tsv.gz` or `prices.sqlite`:
      usearch_key = (card_id << 1) | face_index   (0 = front, 1 = back for visual DFCs)
  - Computes visual training class key:
      (art_group_id, frame_version, border_color, frame_effects_hash, face_index)
    so identical-art reprints share a single metric-learning class!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sqlite3
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

USER_AGENT = "MtgScannerIndexBuilder/0.1 (+https://github.com/mtg-scanner)"


def make_usearch_key(card_id: int, face_index: int) -> int:
    if face_index not in (0, 1):
        raise ValueError(f"face_index must be 0 or 1, got {face_index}")
    if card_id <= 0 or card_id > 0x7FFFFFFF:
        raise ValueError(f"card_id out of uint31 safe range: {card_id}")
    return (int(card_id) << 1) | int(face_index)


def compute_visual_class_key(card: dict[str, Any], face_index: int) -> str:
    """Groups visually identical reprints into the same metric-learning class."""
    faces = card.get("card_faces") or []
    face_obj = faces[face_index] if face_index < len(faces) else {}
    art_group = (
        card.get("illustration_id")
        or face_obj.get("illustration_id")
        or card.get("oracle_id")
        or card["id"]
    )
    frame_version = str(card.get("frame", "2015"))
    border_color = str(card.get("border_color", "black"))
    effects = sorted(str(e) for e in (card.get("frame_effects") or []))
    effects_hash = hashlib.blake2b("|".join(effects).encode("utf-8"), digest_size=6).hexdigest()
    return f"{art_group}:{frame_version}:{border_color}:{effects_hash}:f{face_index}"


def load_id_registry_gz(registry_gz_path: Path) -> dict[str, int]:
    """Reads Phase 1 id_registry.tsv.gz -> {scryfall_id_lower: stable_card_id}."""
    mapping: dict[str, int] = {}
    with gzip.open(registry_gz_path, "rt", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or (line_no == 1 and line == "id\tscryfall_id"):
                continue
            id_str, sid = line.split("\t")
            mapping[sid.lower()] = int(id_str)
    return mapping


def load_id_map_from_sqlite(sqlite_path: Path) -> dict[str, int]:
    """Reads {scryfall_id_lower: id} from Phase 1 prices.sqlite (supports BLOB(16) or TEXT)."""
    import uuid as _uuid

    mapping: dict[str, int] = {}
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        for card_id, sid_raw in conn.execute("SELECT id, scryfall_id FROM cards"):
            if isinstance(sid_raw, (bytes, bytearray)):
                sid = str(_uuid.UUID(bytes=bytes(sid_raw)))
            else:
                sid = str(sid_raw).lower()
            mapping[sid] = int(card_id)
    finally:
        conn.close()
    return mapping


def extract_catalog_faces(
    bulk_gz_path: Path,
    id_map: dict[str, int],
    image_size: str = "normal",
    only_after_date: str | None = None,
    exclude_keys: set[int] | None = None,
    max_cards: int | None = None,
    include_non_playable: bool = False,
) -> list[dict[str, Any]]:
    """Extracts indexable card faces (front + back for visual DFCs) aligned to Phase 1 IDs."""
    non_playable_layouts = {"token", "double_faced_token", "emblem", "art_series", "vanguard", "planar", "scheme"}
    records: list[dict[str, Any]] = []
    seen_cards = 0

    with gzip.open(bulk_gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            card = json.loads(line)
            if card.get("digital") is True:
                continue
            games = card.get("games") or []
            if "paper" not in games:
                continue
            if not include_non_playable and card.get("layout") in non_playable_layouts:
                continue

            if only_after_date:
                released = card.get("released_at") or ""
                if released <= only_after_date:
                    continue

            sid = str(card["id"]).lower()
            card_id = id_map.get(sid)
            if card_id is None:
                continue

            faces = card.get("card_faces")
            is_visual_dfc = (
                isinstance(faces, list)
                and len(faces) >= 2
                and isinstance(faces[0].get("image_uris"), dict)
                and isinstance(faces[1].get("image_uris"), dict)
            )

            face_entries: list[tuple[int, str]] = []
            if is_visual_dfc:
                for fi in (0, 1):
                    url = faces[fi]["image_uris"].get(image_size)
                    if url:
                        face_entries.append((fi, str(url)))
            else:
                uris = card.get("image_uris") or {}
                url = uris.get(image_size)
                if url:
                    face_entries.append((0, str(url)))

            if not face_entries:
                continue

            added_any = False
            for fi, url in face_entries:
                key = make_usearch_key(card_id, fi)
                if exclude_keys and key in exclude_keys:
                    continue
                records.append(
                    {
                        "usearch_key": key,
                        "card_id": card_id,
                        "face_index": fi,
                        "is_dfc": 1 if is_visual_dfc else 0,
                        "scryfall_id": sid,
                        "name": card.get("name", ""),
                        "set_code": str(card.get("set", "")).upper(),
                        "released_at": card.get("released_at", ""),
                        "class_key": compute_visual_class_key(card, fi),
                        "image_url": url,
                    }
                )
                added_any = True

            if added_any:
                seen_cards += 1
                if max_cards is not None and seen_cards >= max_cards:
                    break

    return records


def _fetch_and_resize_jpeg(
    url: str,
    width: int = 192,
    height: int = 268,
    quality: int = 90,
    delay_sec: float = 0.055,
    timeout_sec: float = 20.0,
) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "image/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read()
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            if rgb.size != (width, height):
                rgb = rgb.resize((width, height), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            return buf.getvalue()
    finally:
        time.sleep(delay_sec)


def build_tar_shards_cache(
    records: list[dict[str, Any]],
    out_dir: Path,
    shard_size: int = 10000,
    width: int = 192,
    height: int = 268,
    quality: int = 90,
    workers: int = 6,
    delay_ms: int = 55,
) -> Path:
    """Downloads card faces into resumable `.tar` shards sized 192x268 JPEG q90 (~1.5-1.8 GB total)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    delay_sec = max(0.05, delay_ms / 1000.0)
    shards_meta: list[dict[str, Any]] = []

    for s_idx in range(0, len(records), shard_size):
        chunk = records[s_idx : s_idx + shard_size]
        shard_num = s_idx // shard_size
        tar_path = out_dir / f"shard_{shard_num:04d}.tar"
        done_marker = out_dir / f"shard_{shard_num:04d}.done.json"

        if tar_path.exists() and done_marker.exists():
            meta = json.loads(done_marker.read_text(encoding="utf-8"))
            shards_meta.append(meta)
            print(f"[card_cache] reusing completed {tar_path.name} ({meta['count']} faces)")
            continue

        tmp_tar = tar_path.with_suffix(".tar.tmp")
        saved_records: list[dict[str, Any]] = []
        failed = 0

        with tarfile.open(tmp_tar, "w") as tf:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_rec = {
                    pool.submit(_fetch_and_resize_jpeg, rec["image_url"], width, height, quality, delay_sec): rec
                    for rec in chunk
                }
                for fut in as_completed(future_to_rec):
                    rec = future_to_rec[fut]
                    try:
                        jpeg_bytes = fut.result()
                    except (urllib.error.URLError, TimeoutError, OSError) as exc:
                        failed += 1
                        if failed <= 5:
                            print(f"[card_cache] skip key={rec['usearch_key']} ({rec['name']}): {exc}")
                        continue

                    member_name = f"{rec['usearch_key']}.jpg"
                    info = tarfile.TarInfo(name=member_name)
                    info.size = len(jpeg_bytes)
                    tf.addfile(info, io.BytesIO(jpeg_bytes))
                    saved_records.append({**rec, "member": member_name, "shard": tar_path.name})

        tmp_tar.replace(tar_path)
        meta = {
            "shard": tar_path.name,
            "count": len(saved_records),
            "failed": failed,
            "size_bytes": tar_path.stat().st_size,
            "records": saved_records,
        }
        done_marker.write_text(json.dumps(meta) + "\n", encoding="utf-8")
        shards_meta.append(meta)
        print(
            f"[card_cache] wrote {tar_path.name}: {len(saved_records)} faces, failed={failed}, "
            f"size={meta['size_bytes'] / (1024 * 1024):.1f} MB"
        )

    index_path = out_dir / "catalog_cache_index.json"
    summary = {
        "width": width,
        "height": height,
        "jpeg_quality": quality,
        "total_faces": sum(m["count"] for m in shards_meta),
        "total_shards": len(shards_meta),
        "shards": [{"shard": m["shard"], "count": m["count"], "size_bytes": m["size_bytes"]} for m in shards_meta],
    }
    index_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build resumable 192x268 JPEG tar-shard cache from Scryfall bulk")
    parser.add_argument("--bulk", type=Path, required=True, help="scryfall_default_cards.jsonl.gz")
    parser.add_argument("--registry", type=Path, default=None, help="id_registry.tsv.gz")
    parser.add_argument("--sqlite", type=Path, default=None, help="Alternative: prices.sqlite")
    parser.add_argument("--out-dir", type=Path, default=Path("raw_images/shards_192x268"))
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--height", type=int, default=268)
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--delay-ms", type=int, default=55)
    parser.add_argument("--max-cards", type=int, default=None)
    args = parser.parse_args()

    if args.registry:
        id_map = load_id_registry_gz(args.registry)
    elif args.sqlite:
        id_map = load_id_map_from_sqlite(args.sqlite)
    else:
        raise ValueError("Provide either --registry (id_registry.tsv.gz) or --sqlite (prices.sqlite)")

    records = extract_catalog_faces(args.bulk, id_map, max_cards=args.max_cards)
    print(f"[card_cache] extracted {len(records)} faces (including DFC backs)")
    build_tar_shards_cache(
        records,
        out_dir=args.out_dir,
        shard_size=args.shard_size,
        width=args.width,
        height=args.height,
        quality=args.quality,
        workers=args.workers,
        delay_ms=args.delay_ms,
    )


if __name__ == "__main__":
    main()
