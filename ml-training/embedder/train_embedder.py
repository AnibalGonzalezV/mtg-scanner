"""Resilient training script for MobileNetV3-Large 0.75x embedder (Sub-Center ArcFace + MS Loss).

Reads directly from resumable `.tar` shards produced by `embedder.card_cache` (or a flat manifest).
Each visual class groups identical-art reprints:
  class_key = (art_group_id, frame_version, border_color, frame_effects_hash, face_index)
Samples 2 augmented views per card inside each batch so Multi-Similarity always has hard positives!
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import tarfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from .augmentations import augment_card_view
from .metric_losses import CombinedMetricLoss
from .model_mobilenetv3 import build_embedder_from_config


def load_shard_records(shards_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for marker in sorted(shards_dir.glob("shard_*.done.json")):
        meta = json.loads(marker.read_text(encoding="utf-8"))
        for rec in meta.get("records", []):
            records.append(rec)
    return records


def load_flat_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for item in entries:
        out.append(
            {
                "local_path": item["local_path"],
                "class_key": item.get("class_key") or item["scryfall_id"],
                "usearch_key": int(item.get("usearch_key", 0)),
            }
        )
    return out


class CardMetricDataset(Dataset):
    """Returns 2 independently augmented 160x224 RGB views per sample for positive-pair mining."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        shards_dir: Path | None,
        cfg: dict[str, Any],
    ) -> None:
        self.records = records
        self.shards_dir = shards_dir
        mc = cfg.get("model", {})
        ac = cfg.get("augmentations", {})
        self.out_w = int(mc.get("input_width", 160))
        self.out_h = int(mc.get("input_height", 224))
        jr = ac.get("corner_jitter_frac", [0.02, 0.04])
        self.jitter_range = (float(jr[0]), float(jr[1]))
        self.glare_prob = float(ac.get("glare_prob", 0.75))
        self.shadow_prob = float(ac.get("shadow_prob", 0.50))
        self.blur_prob = float(ac.get("blur_prob", 0.35))

        # Assign dense integer labels grouped by visual class_key
        unique_classes = sorted({r["class_key"] for r in records})
        self.class_to_idx = {c: i for i, c in enumerate(unique_classes)}
        self.num_classes = len(unique_classes)
        self._tar_handles: dict[str, tarfile.TarFile] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _read_rgb(self, rec: dict[str, Any]) -> np.ndarray:
        if "local_path" in rec and rec["local_path"]:
            bgr = cv2.imread(rec["local_path"], cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unreadable image: {rec['local_path']}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        assert self.shards_dir is not None
        shard_name = rec["shard"]
        tf = self._tar_handles.get(shard_name)
        if tf is None:
            tf = tarfile.open(self.shards_dir / shard_name, "r")
            self._tar_handles[shard_name] = tf
        f = tf.extractfile(rec["member"])
        if f is None:
            raise FileNotFoundError(f"Missing member {rec['member']} in {shard_name}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Corrupt JPEG in {shard_name}:{rec['member']}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        rec = self.records[idx]
        rgb = self._read_rgb(rec)
        rng = random.Random()
        v1 = augment_card_view(
            rgb, rng, self.out_w, self.out_h, self.jitter_range, self.glare_prob, self.shadow_prob, self.blur_prob
        )
        v2 = augment_card_view(
            rgb, rng, self.out_w, self.out_h, self.jitter_range, self.glare_prob, self.shadow_prob, self.blur_prob
        )
        # Keep input strictly in [0, 1] RGB (normalization is baked inside MobileNetV3Embedder)
        t1 = torch.from_numpy(v1).permute(2, 0, 1).float() / 255.0
        t2 = torch.from_numpy(v2).permute(2, 0, 1).float() / 255.0
        label = self.class_to_idx[rec["class_key"]]
        return t1, t2, label


def save_checkpoint(
    path: Path,
    epoch: int,
    global_step: int,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    best_loss: float,
    cfg: dict[str, Any],
    num_classes: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model_state": model.state_dict(),
            "criterion_state": criterion.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "best_loss": best_loss,
            "num_classes": num_classes,
            "config": cfg,
        },
        tmp,
    )
    tmp.replace(path)


def train_embedder(
    cfg_path: Path,
    shards_dir: Path | None,
    flat_manifest: Path | None,
    checkpoint_dir: Path,
    epochs: int | None = None,
    batch_size: int | None = None,
    device_str: str | None = None,
    resume: bool = True,
    max_steps: int | None = None,
    num_workers: int | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("training", {})

    if shards_dir is not None:
        records = load_shard_records(shards_dir)
    elif flat_manifest is not None:
        records = load_flat_manifest_records(flat_manifest)
    else:
        raise ValueError("Provide either --shards-dir or --flat-manifest")

    if not records:
        raise RuntimeError("No card records found for embedder training.")

    total_epochs = int(epochs if epochs is not None else tc.get("epochs", 45))
    bs = int(batch_size if batch_size is not None else tc.get("batch_size", 128))
    workers = int(num_workers if num_workers is not None else tc.get("num_workers", 4))
    lr = float(tc.get("lr", 0.0015))
    min_lr = float(tc.get("min_lr", 0.00003))
    warmup_epochs = int(tc.get("warmup_epochs", 2))
    weight_decay = float(tc.get("weight_decay", 0.0002))
    grad_clip = float(tc.get("grad_clip_norm", 5.0))

    device = torch.device(device_str) if device_str else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tc.get("amp", True)) and device.type == "cuda"

    ds = CardMetricDataset(records, shards_dir=shards_dir, cfg=cfg)
    loader = DataLoader(
        ds,
        batch_size=min(bs, len(ds)),
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(ds) >= 2,
    )

    model = build_embedder_from_config(cfg).to(device)
    criterion = CombinedMetricLoss(num_classes=ds.num_classes, cfg=cfg).to(device)
    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(warmup_epochs, 1))
        progress = float(epoch_idx - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return (min_lr / lr) + (1.0 - min_lr / lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    param_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[embedder_train] device={device}, amp={use_amp}, faces={len(ds)}, "
        f"visual_classes={ds.num_classes}, backbone_params={param_m:.2f}M"
    )

    last_ckpt = checkpoint_dir / "last.pt"
    best_ckpt = checkpoint_dir / "best.pt"
    start_epoch = 0
    global_step = 0
    best_loss = float("inf")

    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if int(ckpt.get("num_classes", ds.num_classes)) == ds.num_classes:
            criterion.load_state_dict(ckpt["criterion_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        print(f"[embedder_train] resumed from {last_ckpt} at epoch {start_epoch}/{total_epochs}")

    history: list[dict[str, Any]] = []
    stop_early = False

    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()
        model.train()
        criterion.train()
        running = {"total": 0.0, "arcface": 0.0, "ms": 0.0}
        steps_in_epoch = 0

        for v1, v2, labels in loader:
            imgs = torch.cat([v1, v2], dim=0).to(device, non_blocking=True)
            lbls = torch.cat([labels, labels], dim=0).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    emb = model(imgs)
                    loss_dict = criterion(emb, lbls)
                loss = loss_dict["total"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite embedder loss at epoch={epoch}, step={global_step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                emb = model(imgs)
                loss_dict = criterion(emb, lbls)
                loss = loss_dict["total"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite embedder loss at epoch={epoch}, step={global_step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                optimizer.step()

            global_step += 1
            steps_in_epoch += 1
            for k in running:
                running[k] += float(loss_dict[k].item())

            if max_steps is not None and global_step >= max_steps:
                stop_early = True
                break

        scheduler.step()
        denom = max(steps_in_epoch, 1)
        avg = {k: round(v / denom, 5) for k, v in running.items()}
        dt = time.time() - t0
        print(
            f"[embedder epoch {epoch:03d}/{total_epochs}] loss={avg['total']:.4f} "
            f"(arcface={avg['arcface']:.4f}, ms={avg['ms']:.4f}) ({dt:.1f}s)"
        )
        history.append({"epoch": epoch, "step": global_step, "sec": round(dt, 2), **avg})

        save_checkpoint(
            last_ckpt, epoch, global_step, model, criterion, optimizer, scheduler, scaler,
            min(best_loss, avg["total"]), cfg, ds.num_classes
        )
        if avg["total"] <= best_loss:
            best_loss = avg["total"]
            save_checkpoint(
                best_ckpt, epoch, global_step, model, criterion, optimizer, scheduler, scaler,
                best_loss, cfg, ds.num_classes
            )

        if stop_early:
            print(f"[embedder_train] reached max_steps={max_steps}, stopping cleanly.")
            break

    summary = {"best_loss": best_loss, "epochs_run": len(history), "history": history, "best_ckpt": str(best_ckpt)}
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "train_history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Large 0.75x card embedder")
    parser.add_argument("--config", type=Path, default=Path("configs/embedder_mobilenetv3.yaml"))
    parser.add_argument("--shards-dir", type=Path, default=None)
    parser.add_argument("--flat-manifest", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/embedder_mobilenetv3_l075"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    train_embedder(
        cfg_path=args.config,
        shards_dir=args.shards_dir,
        flat_manifest=args.flat_manifest,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device_str=args.device,
        resume=not args.no_resume,
        max_steps=args.max_steps,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
