"""Resilient PyTorch training script for YOLOX-Quad (Colab/Kaggle GPU & local CPU smoke test).

Features:
  - Automatic resume from latest checkpoint (`last.pt`) so free Colab/Kaggle disconnects lose zero epochs
  - Cosine LR schedule with linear warmup + gradient clipping + EMA weights
  - Automatic AMP mixed precision on CUDA (disabled on CPU)
  - Periodic validation with mAP@50, Recall, and Corner NME
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import CocoQuadDataset, collate_coco_quad
from .eval_detector import evaluate_pytorch_model
from .losses import YOLOXQuadLoss
from .model_yolox_quad import build_model_from_config


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9998) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_checkpoint(
    path: Path,
    epoch: int,
    global_step: int,
    model: torch.nn.Module,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    best_metric: float,
    cfg: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model_state": model.state_dict(),
            "ema_state": ema.ema.state_dict(),
            "ema_updates": ema.updates,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "best_metric": best_metric,
            "config": cfg,
        },
        tmp,
    )
    tmp.replace(path)


def train(
    cfg_path: Path,
    train_dir: Path,
    val_dir: Path | None,
    checkpoint_dir: Path,
    epochs: int | None = None,
    batch_size: int | None = None,
    device_str: str | None = None,
    resume: bool = True,
    max_steps: int | None = None,
    num_workers: int | None = None,
) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    tc = cfg.get("training", {})
    mc = cfg.get("model", {})

    input_size = int(mc.get("input_size", 512))
    total_epochs = int(epochs if epochs is not None else tc.get("epochs", 80))
    bs = int(batch_size if batch_size is not None else tc.get("batch_size", 32))
    workers = int(num_workers if num_workers is not None else tc.get("num_workers", 4))
    lr = float(tc.get("lr", 0.002))
    min_lr = float(tc.get("min_lr", 0.00005))
    warmup_epochs = int(tc.get("warmup_epochs", 3))
    weight_decay = float(tc.get("weight_decay", 0.0005))
    grad_clip = float(tc.get("grad_clip_norm", 10.0))
    val_every = int(tc.get("val_every_epochs", 5))

    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = bool(tc.get("amp", True)) and device.type == "cuda"
    print(f"[train] device={device}, amp={use_amp}, epochs={total_epochs}, batch_size={bs}")

    train_ds = CocoQuadDataset(train_dir, input_size=input_size, augment=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_coco_quad,
        drop_last=len(train_ds) >= bs,
    )

    val_loader = None
    if val_dir is not None and (val_dir / "annotations.json").exists():
        val_ds = CocoQuadDataset(val_dir, input_size=input_size, augment=False)
        val_loader = DataLoader(
            val_ds,
            batch_size=min(bs, 16),
            shuffle=False,
            num_workers=min(workers, 2),
            collate_fn=collate_coco_quad,
        )

    model = build_model_from_config(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[train] model={mc.get('variant','tiny')}/{mc.get('backbone','cspdarknet')} params={param_count/1e6:.2f}M")

    criterion = YOLOXQuadLoss(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(warmup_epochs, 1))
        progress = float(epoch_idx - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return (min_lr / lr) + (1.0 - min_lr / lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    ema = ModelEMA(model, decay=float(tc.get("ema_decay", 0.9998)))

    start_epoch = 0
    global_step = 0
    best_metric = -1.0
    last_ckpt = checkpoint_dir / "last.pt"
    best_ckpt = checkpoint_dir / "best.pt"

    if resume and last_ckpt.exists():
        print(f"[train] resuming from checkpoint: {last_ckpt}")
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        ema.ema.load_state_dict(ckpt["ema_state"])
        ema.updates = int(ckpt.get("ema_updates", 0))
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_metric = float(ckpt.get("best_metric", -1.0))
        print(f"[train] resumed at epoch {start_epoch}/{total_epochs}, best_metric={best_metric:.4f}")

    history: list[dict[str, Any]] = []
    stop_early = False

    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()
        model.train()
        running = {"total": 0.0, "obj": 0.0, "box": 0.0, "quad": 0.0, "convex": 0.0}
        steps_in_epoch = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    obj_l, pred_b, pred_q = model(imgs)
                    loss_dict = criterion(
                        obj_l, pred_b, pred_q, model.anchor_grid, model.anchor_stride, targets, float(input_size)
                    )
                loss = loss_dict["total"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss detected at epoch={epoch}, step={global_step}: {loss_dict}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                obj_l, pred_b, pred_q = model(imgs)
                loss_dict = criterion(
                    obj_l, pred_b, pred_q, model.anchor_grid, model.anchor_stride, targets, float(input_size)
                )
                loss = loss_dict["total"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss detected at epoch={epoch}, step={global_step}: {loss_dict}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            ema.update(model)
            global_step += 1
            steps_in_epoch += 1
            for k in running:
                running[k] += float(loss_dict[k].item())

            if max_steps is not None and global_step >= max_steps:
                stop_early = True
                break

        scheduler.step()
        denom = max(steps_in_epoch, 1)
        avg_loss = {k: round(v / denom, 5) for k, v in running.items()}
        dt = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        record: dict[str, Any] = {"epoch": epoch, "step": global_step, "lr": cur_lr, "sec": round(dt, 2), **avg_loss}
        print(
            f"[epoch {epoch:03d}/{total_epochs}] loss={avg_loss['total']:.4f} "
            f"(obj={avg_loss['obj']:.4f}, box={avg_loss['box']:.4f}, quad={avg_loss['quad']:.4f}) "
            f"lr={cur_lr:.6f} ({dt:.1f}s)"
        )

        # Validation + best checkpoint tracking
        score = -avg_loss["total"]
        if val_loader is not None and (((epoch + 1) % val_every == 0) or (epoch + 1 == total_epochs) or stop_early):
            metrics = evaluate_pytorch_model(ema.ema, val_loader, device=device, cfg=cfg)
            record["val"] = metrics
            score = metrics["map50"] - 0.5 * metrics["corner_nme"]
            print(
                f"  [val] mAP@50={metrics['map50']:.4f} recall={metrics['recall']:.4f} "
                f"precision={metrics['precision']:.4f} corner_nme={metrics['corner_nme']:.4f}"
            )

        history.append(record)
        save_checkpoint(last_ckpt, epoch, global_step, model, ema, optimizer, scheduler, scaler, max(best_metric, score), cfg)
        if score >= best_metric:
            best_metric = score
            save_checkpoint(best_ckpt, epoch, global_step, model, ema, optimizer, scheduler, scaler, best_metric, cfg)

        if stop_early:
            print(f"[train] reached max_steps={max_steps}, stopping cleanly.")
            break

    summary = {"best_metric": best_metric, "epochs_run": len(history), "history": history, "last_ckpt": str(last_ckpt), "best_ckpt": str(best_ckpt)}
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "train_history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOX-Quad detector")
    parser.add_argument("--config", type=Path, default=Path("configs/detector_yolox_quad.yaml"))
    parser.add_argument("--train-dir", type=Path, default=Path("datasets/synthetic_v1/train"))
    parser.add_argument("--val-dir", type=Path, default=Path("datasets/synthetic_v1/val"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/yolox_quad_tiny"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    train(
        cfg_path=args.config,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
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
