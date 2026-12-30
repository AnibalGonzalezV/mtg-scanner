"""Metric learning losses for fine-grained MTG card identification:
  - Sub-Center ArcFace (K sub-centers per visual class absorb strong plastic glare outliers)
  - Multi-Similarity Loss (online hard-positive / hard-negative mining inside each batch)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFaceLoss(nn.Module):
    """Sub-Center ArcFace (Deng et al., ECCV 2020) implemented cleanly in PyTorch."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        s: float = 32.0,
        m: float = 0.35,
        sub_centers: int = 3,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.s = s
        self.m = m
        self.k = max(1, sub_centers)
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

        self.weight = nn.Parameter(torch.empty(num_classes * self.k, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """embeddings: [B, D] L2-normalized, labels: [B] long in [0, num_classes)."""
        w_norm = F.normalize(self.weight, p=2, dim=1, eps=1e-12)
        cosine_all = F.linear(embeddings, w_norm)  # [B, C*K]
        cosine_all = cosine_all.view(-1, self.num_classes, self.k)
        # Max similarity across K sub-centers per class
        cosine = cosine_all.max(dim=-1).values  # [B, C]
        cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-12))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits = logits * self.s
        return F.cross_entropy(logits, labels)


class MultiSimilarityLoss(nn.Module):
    """Multi-Similarity Loss (Wang et al., CVPR 2019) operating on L2-normalized embeddings."""

    def __init__(self, alpha: float = 2.0, beta: float = 40.0, base: float = 0.5) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.base = base

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        bsz = embeddings.shape[0]
        if bsz < 2:
            return embeddings.sum() * 0.0

        sim_mat = embeddings @ embeddings.t()  # [B, B]
        labels_eq = labels.view(-1, 1).eq(labels.view(1, -1))
        eye = torch.eye(bsz, dtype=torch.bool, device=embeddings.device)
        pos_mask = labels_eq & ~eye
        neg_mask = ~labels_eq

        losses = []
        for i in range(bsz):
            pos_sims = sim_mat[i][pos_mask[i]]
            neg_sims = sim_mat[i][neg_mask[i]]
            if pos_sims.numel() == 0 or neg_sims.numel() == 0:
                continue

            # Online pair mining (relaxed margin eps=0.1)
            hard_pos = pos_sims[pos_sims - 0.1 < neg_sims.max()]
            hard_neg = neg_sims[neg_sims + 0.1 > pos_sims.min()]
            if hard_pos.numel() == 0 or hard_neg.numel() == 0:
                continue

            pos_loss = (1.0 / self.alpha) * torch.log(
                1.0 + torch.sum(torch.exp(-self.alpha * (hard_pos - self.base)))
            )
            neg_loss = (1.0 / self.beta) * torch.log(
                1.0 + torch.sum(torch.exp(self.beta * (hard_neg - self.base)))
            )
            losses.append(pos_loss + neg_loss)

        if not losses:
            return embeddings.sum() * 0.0
        return torch.stack(losses).mean()


class CombinedMetricLoss(nn.Module):
    def __init__(self, num_classes: int, cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        mc = (cfg or {}).get("model", {})
        lc = (cfg or {}).get("loss", {})
        emb_dim = int(mc.get("embedding_dim", 128))

        self.arcface = SubCenterArcFaceLoss(
            embedding_dim=emb_dim,
            num_classes=num_classes,
            s=float(lc.get("arcface_s", 32.0)),
            m=float(lc.get("arcface_m", 0.35)),
            sub_centers=int(lc.get("arcface_sub_centers", 3)),
        )
        self.ms = MultiSimilarityLoss(
            alpha=float(lc.get("ms_alpha", 2.0)),
            beta=float(lc.get("ms_beta", 40.0)),
            base=float(lc.get("ms_base", 0.5)),
        )
        self.ms_weight = float(lc.get("ms_weight", 0.35))

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        l_arc = self.arcface(embeddings, labels)
        l_ms = self.ms(embeddings, labels)
        total = l_arc + self.ms_weight * l_ms
        return {
            "total": total,
            "arcface": l_arc.detach(),
            "ms": l_ms.detach(),
        }
