"""Losses for YOLOX-Quad:
  - Binary Focal/BCE objectness loss
  - CIoU bounding-box regression loss
  - Half-turn-invariant WingLoss over the 4 canonical corners (eliminates 180-deg flip spikes!)
  - Convexity penalty (keeps predicted quadrilateral strictly clockwise & non-self-intersecting)
  - Weak MTG aspect-ratio regularizer (63 / 88 = 0.7159)
  - SimOTA-lite dynamic top-k anchor assignment
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MTG_ASPECT = 63.0 / 88.0


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    return torch.stack([0.5 * (x1 + x2), 0.5 * (y1 + y2), (x2 - x1).clamp(min=0.0), (y2 - y1).clamp(min=0.0)], dim=-1)


def pairwise_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """boxes1: [N, 4], boxes2: [M, 4] -> [N, M] IoU."""
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def ciou_loss(pred_cxcywh: torch.Tensor, target_cxcywh: torch.Tensor) -> torch.Tensor:
    """Numerically stable CIoU loss returning [K] values."""
    p = cxcywh_to_xyxy(pred_cxcywh)
    t = cxcywh_to_xyxy(target_cxcywh)

    lt = torch.maximum(p[:, :2], t[:, :2])
    rb = torch.minimum(p[:, 2:], t[:, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, 0] * wh[:, 1]

    pw = pred_cxcywh[:, 2].clamp(min=1e-4)
    ph = pred_cxcywh[:, 3].clamp(min=1e-4)
    tw = target_cxcywh[:, 2].clamp(min=1e-4)
    th = target_cxcywh[:, 3].clamp(min=1e-4)

    union = pw * ph + tw * th - inter
    iou = inter / union.clamp(min=1e-6)

    # Enclosing box diagonal
    enc_lt = torch.minimum(p[:, :2], t[:, :2])
    enc_rb = torch.maximum(p[:, 2:], t[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=1e-4)
    c2 = enc_wh[:, 0] ** 2 + enc_wh[:, 1] ** 2

    rho2 = (pred_cxcywh[:, 0] - target_cxcywh[:, 0]) ** 2 + (
        pred_cxcywh[:, 1] - target_cxcywh[:, 1]
    ) ** 2

    v = (4.0 / (math.pi**2)) * torch.pow(torch.atan(tw / th) - torch.atan(pw / ph), 2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v).clamp(min=1e-6)

    ciou = iou - (rho2 / c2.clamp(min=1e-6) + alpha * v)
    return (1.0 - ciou).clamp(min=0.0, max=4.0)


def wing_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    w: float = 10.0,
    epsilon: float = 2.0,
) -> torch.Tensor:
    """Elementwise WingLoss (Feng et al.) for crisp sub-pixel corner regression."""
    diff = (pred - target).abs()
    c = w - w * math.log(1.0 + w / epsilon)
    small = w * torch.log(1.0 + diff / epsilon)
    large = diff - c
    return torch.where(diff < w, small, large)


def quad_corner_loss(
    pred_quad: torch.Tensor,
    target_quad: torch.Tensor,
    mode: str = "half_turn_invariant",
    wing_w: float = 10.0,
    wing_epsilon: float = 2.0,
) -> torch.Tensor:
    """Computes per-instance corner WingLoss with optional 180-deg flip invariance.

    pred_quad / target_quad: [K, 8] flattened (x0,y0, x1,y1, x2,y2, x3,y3).
    """
    direct = wing_loss(pred_quad, target_quad, w=wing_w, epsilon=wing_epsilon).mean(dim=-1)
    if mode != "half_turn_invariant":
        return direct

    # Rotate GT order by 2 vertices (180 degrees): [2, 3, 0, 1]
    flipped_gt = torch.cat([target_quad[:, 4:8], target_quad[:, 0:4]], dim=-1)
    flipped = wing_loss(pred_quad, flipped_gt, w=wing_w, epsilon=wing_epsilon).mean(dim=-1)
    return torch.minimum(direct, flipped)


def convexity_penalty(pred_quad: torch.Tensor, norm_scale: float = 512.0) -> torch.Tensor:
    """Penalizes non-convex / bowtie / inverted-winding quadrilaterals.

    In image coordinates (Y downward), clockwise order TL->TR->BR->BL yields
    positive cross products (e_i x e_{i+1} > 0) at all 4 vertices.
    """
    pts = pred_quad.view(-1, 4, 2) / norm_scale
    edges = torch.roll(pts, shifts=-1, dims=1) - pts  # [K, 4, 2]
    next_edges = torch.roll(edges, shifts=-1, dims=1)
    cross = edges[..., 0] * next_edges[..., 1] - edges[..., 1] * next_edges[..., 0]
    # Penalize negative (concave or flipped) turns smoothly
    return F.relu(-cross).mean(dim=-1)


def aspect_ratio_penalty(pred_quad: torch.Tensor) -> torch.Tensor:
    """Weak regularizer encouraging edge ratio (short/long) near MTG 63/88 = 0.7159."""
    pts = pred_quad.view(-1, 4, 2)
    e0 = torch.norm(pts[:, 1] - pts[:, 0], dim=-1).clamp(min=1.0)
    e1 = torch.norm(pts[:, 2] - pts[:, 1], dim=-1).clamp(min=1.0)
    e2 = torch.norm(pts[:, 3] - pts[:, 2], dim=-1).clamp(min=1.0)
    e3 = torch.norm(pts[:, 0] - pts[:, 3], dim=-1).clamp(min=1.0)
    short = 0.5 * (e0 + e2)
    long = 0.5 * (e1 + e3)
    ratio = short / long.clamp(min=1.0)
    return F.smooth_l1_loss(ratio, torch.full_like(ratio, MTG_ASPECT), reduction="none", beta=0.1)


class YOLOXQuadLoss(nn.Module):
    """Combined objectness + CIoU + half-turn-invariant WingLoss + convexity loss."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        lc = (cfg or {}).get("loss", {})
        self.corner_order_mode: str = lc.get("corner_order_mode", "half_turn_invariant")
        self.wing_w = float(lc.get("wing_w", 10.0))
        self.wing_epsilon = float(lc.get("wing_epsilon", 2.0))
        self.obj_weight = float(lc.get("obj_weight", 1.0))
        self.box_weight = float(lc.get("box_weight", 5.0))
        self.quad_weight = float(lc.get("quad_weight", 2.5))
        self.convex_weight = float(lc.get("convex_weight", 1.0))
        self.aspect_weight = float(lc.get("aspect_weight", 0.25))
        self.topk = int(lc.get("label_assign_topk", 9))

    @torch.no_grad()
    def _assign_targets(
        self,
        anchor_centers: torch.Tensor,  # [N, 2]
        anchor_strides: torch.Tensor,  # [N]
        pred_obj_logits: torch.Tensor, # [N, 1]
        pred_boxes_xyxy: torch.Tensor, # [N, 4]
        gt_boxes_xyxy: torch.Tensor,   # [G, 4]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """SimOTA-lite dynamic top-k assignment restricted to GT box + center prior.

        Returns:
          fg_mask: [N] bool
          matched_gt_idx: [N_fg] long
        """
        num_anchors = anchor_centers.shape[0]
        num_gt = gt_boxes_xyxy.shape[0]
        if num_gt == 0:
            return torch.zeros(num_anchors, dtype=torch.bool, device=anchor_centers.device), torch.zeros(
                0, dtype=torch.long, device=anchor_centers.device
            )

        ax = anchor_centers[:, 0:1]  # [N, 1]
        ay = anchor_centers[:, 1:2]
        gx1, gy1, gx2, gy2 = gt_boxes_xyxy[:, 0], gt_boxes_xyxy[:, 1], gt_boxes_xyxy[:, 2], gt_boxes_xyxy[:, 3]
        gcx = 0.5 * (gx1 + gx2)
        gcy = 0.5 * (gy1 + gy2)

        in_box = (ax >= gx1[None, :]) & (ax <= gx2[None, :]) & (ay >= gy1[None, :]) & (ay <= gy2[None, :])
        radius = 2.5 * anchor_strides[:, None]
        in_center = (
            (ax >= gcx[None, :] - radius)
            & (ax <= gcx[None, :] + radius)
            & (ay >= gcy[None, :] - radius)
            & (ay <= gcy[None, :] + radius)
        )
        cand = in_box | in_center  # [N, G]

        # Ensure every GT has at least its closest anchor inside candidate pool
        dist2 = (ax - gcx[None, :]) ** 2 + (ay - gcy[None, :]) ** 2
        closest_idx = dist2.argmin(dim=0)  # [G]
        cand[closest_idx, torch.arange(num_gt, device=cand.device)] = True

        ious = pairwise_iou_xyxy(pred_boxes_xyxy, gt_boxes_xyxy)  # [N, G]
        iou_loss = -torch.log(ious.clamp(min=1e-6))
        obj_prob = torch.sigmoid(pred_obj_logits).clamp(min=1e-6, max=1.0 - 1e-6)
        obj_loss = -torch.log(obj_prob)  # [N, 1]

        cost = obj_loss + 3.0 * iou_loss + 1e5 * (~cand).float()

        # Assign top-k anchors dynamically per GT
        matching_matrix = torch.zeros((num_anchors, num_gt), dtype=torch.bool, device=cost.device)
        k_cap = min(self.topk, num_anchors)
        for g in range(num_gt):
            k_dyn = max(1, min(k_cap, int(torch.topk(ious[:, g], k=k_cap).values.clamp(min=0.0).sum().item())))
            best_a = torch.topk(cost[:, g], k=k_dyn, largest=False).indices
            matching_matrix[best_a, g] = True

        # Resolve anchors claimed by multiple GTs by lowest cost
        fg_mask = matching_matrix.any(dim=1)
        matched_gt_idx = cost[fg_mask].argmin(dim=1)
        return fg_mask, matched_gt_idx

    def forward(
        self,
        obj_logits: torch.Tensor,   # [B, N, 1]
        pred_boxes: torch.Tensor,   # [B, N, 4] cxcywh px
        pred_quads: torch.Tensor,   # [B, N, 8] px
        anchor_grid: torch.Tensor,  # [1, N, 2]
        anchor_stride: torch.Tensor,# [1, N, 1]
        targets: list[dict[str, torch.Tensor]],
        input_size: float = 512.0,
    ) -> dict[str, torch.Tensor]:
        bsz = obj_logits.shape[0]
        device = obj_logits.device
        anchor_centers = ((anchor_grid[0] + 0.5) * anchor_stride[0]).to(device)
        strides_flat = anchor_stride[0, :, 0].to(device)

        total_obj_targets = torch.zeros_like(obj_logits)
        box_losses = []
        quad_losses = []
        convex_losses = []
        aspect_losses = []
        total_fg = 0

        for b in range(bsz):
            gt_boxes_xyxy = targets[b]["boxes"].to(device)  # [G, 4]
            gt_quads = targets[b]["quads"].to(device)       # [G, 8]

            if gt_boxes_xyxy.shape[0] == 0:
                continue

            pred_xyxy_b = cxcywh_to_xyxy(pred_boxes[b])
            fg_mask, matched_gt = self._assign_targets(
                anchor_centers=anchor_centers,
                anchor_strides=strides_flat,
                pred_obj_logits=obj_logits[b],
                pred_boxes_xyxy=pred_xyxy_b,
                gt_boxes_xyxy=gt_boxes_xyxy,
            )
            num_fg_b = int(fg_mask.sum().item())
            if num_fg_b == 0:
                continue
            total_fg += num_fg_b

            total_obj_targets[b, fg_mask, 0] = 1.0
            fg_pred_boxes = pred_boxes[b, fg_mask]
            fg_gt_boxes = xyxy_to_cxcywh(gt_boxes_xyxy[matched_gt])
            fg_pred_quads = pred_quads[b, fg_mask]
            fg_gt_quads = gt_quads[matched_gt]

            box_losses.append(ciou_loss(fg_pred_boxes, fg_gt_boxes))
            quad_losses.append(
                quad_corner_loss(
                    fg_pred_quads,
                    fg_gt_quads,
                    mode=self.corner_order_mode,
                    wing_w=self.wing_w,
                    wing_epsilon=self.wing_epsilon,
                )
            )
            convex_losses.append(convexity_penalty(fg_pred_quads, norm_scale=input_size))
            aspect_losses.append(aspect_ratio_penalty(fg_pred_quads))

        denom = max(float(total_fg), 1.0)
        obj_loss = F.binary_cross_entropy_with_logits(
            obj_logits, total_obj_targets, reduction="sum"
        ) / denom

        if total_fg > 0:
            l_box = torch.cat(box_losses).sum() / denom
            # Scale WingLoss pixels down gently so gradients remain balanced across batch sizes
            l_quad = (torch.cat(quad_losses).sum() / denom) / (input_size * 0.05)
            l_conv = torch.cat(convex_losses).sum() / denom
            l_asp = torch.cat(aspect_losses).sum() / denom
        else:
            zero = obj_logits.sum() * 0.0
            l_box = zero
            l_quad = zero
            l_conv = zero
            l_asp = zero

        total = (
            self.obj_weight * obj_loss
            + self.box_weight * l_box
            + self.quad_weight * l_quad
            + self.convex_weight * l_conv
            + self.aspect_weight * l_asp
        )
        return {
            "total": total,
            "obj": obj_loss.detach(),
            "box": l_box.detach(),
            "quad": l_quad.detach(),
            "convex": l_conv.detach(),
            "aspect": l_asp.detach(),
            "num_fg": torch.tensor(float(total_fg), device=device),
        }
