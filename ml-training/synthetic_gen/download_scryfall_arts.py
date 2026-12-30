"""Respectful Scryfall card art downloader with local caching (50-100 ms rate limit).

Reads `data-pipeline/tmp/scryfall_default_cards.jsonl.gz` (already downloaded in Phase 1)
to sample a diverse stratified subset covering all frames (retro 1993/1997, modern 2003,
2015, borderless, showcase, white-border, DFCs, split/adventure, artifacts, lands).

Caches downloaded images under `ml-training/raw_images/` (git-ignored).
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "MtgScannerMLTrainer/0.1 (+https://github.com/mtg-scanner)"


def _classify_bucket(card: dict[str, Any]) -> str:
    frame = card.get("frame", "2015")
    border = card.get("border_color", "black")
    effects = set(card.get("frame_effects") or [])
    layout = card.get("layout", "normal")
    if layout in ("transform", "modal_dfc"):
        return "dfc"
    if layout in ("split", "adventure"):
        return "split_adventure"
    if border == "borderless" or "borderless" in effects:
        return "borderless"
    if "showcase" in effects:
        return "showcase"
    if border == "white":
        return "white_border"
    if frame in ("1993", "1997", "old"):
        return "retro"
    if frame == "2003":
        return "modern_2003"
    if "extendedart" in effects:
        return "extended_art"
    return "standard_2015"


def _extract_image_url(card: dict[str, Any], image_size: str = "normal") -> str | None:
    uris = card.get("image_uris")
    if isinstance(uris, dict) and uris.get(image_size):
        return str(uris[image_size])
    faces = card.get("card_faces")
    if isinstance(faces, list) and len(faces) > 0:
        face0 = faces[0]
        if isinstance(face0, dict) and isinstance(face0.get("image_uris"), dict):
            return face0["image_uris"].get(image_size)
    return None


def sample_cards_from_bulk(
    bulk_gz_path: Path,
    max_cards: int,
    seed: int = 42,
    image_size: str = "normal",
) -> list[dict[str, Any]]:
    """Stratified sampling from Scryfall default_cards.jsonl.gz."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}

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
            if card.get("layout") in (
                "token",
                "double_faced_token",
                "emblem",
                "art_series",
                "vanguard",
                "planar",
                "scheme",
            ):
                continue
            url = _extract_image_url(card, image_size=image_size)
            if not url:
                continue

            bucket = _classify_bucket(card)
            buckets.setdefault(bucket, []).append(
                {
                    "scryfall_id": card["id"],
                    "name": card.get("name", ""),
                    "set": card.get("set", "").upper(),
                    "bucket": bucket,
                    "border_color": card.get("border_color", "black"),
                    "image_url": url,
                }
            )

    for items in buckets.values():
        rng.shuffle(items)

    # Round-robin across buckets so rare frames (borderless, white-border, DFC, retro) are well represented
    selected: list[dict[str, Any]] = []
    bucket_names = sorted(buckets.keys())
    idx = 0
    while len(selected) < max_cards:
        added_this_round = False
        for name in bucket_names:
            items = buckets[name]
            if idx < len(items):
                selected.append(items[idx])
                added_this_round = True
                if len(selected) >= max_cards:
                    break
        if not added_this_round:
            break
        idx += 1

    return selected


def download_card_image(
    url: str,
    dest: Path,
    delay_sec: float = 0.08,
    timeout_sec: float = 20.0,
) -> bool:
    """Downloads one image if not cached. Returns True if fetched over network."""
    if dest.exists() and dest.stat().st_size > 1024:
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "image/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = resp.read()
        if len(data) < 1024:
            raise ValueError(f"Suspiciously small image ({len(data)} bytes) from {url}")
        part = dest.with_suffix(dest.suffix + ".part")
        part.write_bytes(data)
        part.replace(dest)
    finally:
        # Respect Scryfall API rate limit (50-100 ms between requests)
        time.sleep(delay_sec)
    return True


def fetch_subset(
    bulk_gz_path: Path,
    out_dir: Path,
    max_cards: int = 30,
    delay_ms: int = 80,
    seed: int = 42,
    image_size: str = "normal",
) -> Path:
    """Samples and downloads a stratified subset into out_dir, writing manifest_arts.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sampled = sample_cards_from_bulk(
        bulk_gz_path=bulk_gz_path,
        max_cards=max_cards,
        seed=seed,
        image_size=image_size,
    )
    delay_sec = max(0.05, delay_ms / 1000.0)

    manifest: list[dict[str, Any]] = []
    downloaded_count = 0
    cached_count = 0
    failed_count = 0

    for item in sampled:
        dest = out_dir / f"{item['scryfall_id']}.jpg"
        try:
            did_fetch = download_card_image(item["image_url"], dest, delay_sec=delay_sec)
            if did_fetch:
                downloaded_count += 1
            else:
                cached_count += 1
            manifest.append({**item, "local_path": str(dest)})
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            failed_count += 1
            print(f"[scryfall_arts] skipped {item['scryfall_id']} ({item['name']}): {exc}")

    manifest_path = out_dir / "manifest_arts.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[scryfall_arts] ready={len(manifest)} (downloaded={downloaded_count}, "
        f"cached={cached_count}, failed={failed_count}) -> {manifest_path}"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download stratified MTG card art subset from Scryfall")
    parser.add_argument(
        "--bulk",
        type=Path,
        default=Path("../data-pipeline/tmp/scryfall_default_cards.jsonl.gz"),
        help="Path to Scryfall default_cards.jsonl.gz",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("raw_images"))
    parser.add_argument("--max-cards", type=int, default=30)
    parser.add_argument("--delay-ms", type=int, default=80, help="Delay between requests (min 50 ms)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", choices=["small", "normal", "large"], default="normal")
    args = parser.parse_args()

    fetch_subset(
        bulk_gz_path=args.bulk,
        out_dir=args.out_dir,
        max_cards=args.max_cards,
        delay_ms=args.delay_ms,
        seed=args.seed,
        image_size=args.size,
    )


if __name__ == "__main__":
    main()
