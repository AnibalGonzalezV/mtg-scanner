"""MobileNetV3-Large 0.75x visual embedder with IN-GRAPH ImageNet normalization (BSD-3 / Apache 2.0).

Contract (see docs/architecture/embedder-contract.md):
  - Input:  card_images [B, 3, 224, 160] float32 RGB in [0.0, 1.0] (NHWC in LiteRT)
            Mean/std subtraction is baked INSIDE the model graph so C++ sends raw RGB [0,1].
  - Output: embedding   [B, 128] float32 L2-normalized unit vector (||e||_2 = 1.0)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

EMBEDDING_I8_SCALE = 127.0


def quantize_embedding_i8(vec_f32: np.ndarray, scale: float = EMBEDDING_I8_SCALE) -> np.ndarray:
    """Symmetric float32 -> int8 quantization matching the Phase 4 C++ implementation exactly.

    C++ equivalent:
      static_cast<int8_t>(std::clamp(std::nearbyint(e[i] * 127.0f), -127.0f, 127.0f))
    """
    return np.clip(np.rint(vec_f32 * scale), -127.0, 127.0).astype(np.int8)


class MobileNetV3Embedder(nn.Module):
    """Compact metric-learning card embedder outputting L2-normalized 128-d vectors."""

    def __init__(
        self,
        width_mult: float = 0.75,
        embedding_dim: int = 128,
        dropout: float = 0.15,
        pretrained: bool = False,
        imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        self.width_mult = width_mult
        self.embedding_dim = embedding_dim

        # Baked-in input normalization (registered buffers travel into ONNX / LiteRT constants)
        mean_t = torch.tensor(imagenet_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(imagenet_std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("input_mean", mean_t, persistent=True)
        self.register_buffer("input_std", std_t, persistent=True)

        use_weights = None
        if pretrained:
            if abs(width_mult - 1.0) < 1e-6:
                use_weights = MobileNet_V3_Large_Weights.DEFAULT
            else:
                print(
                    f"[embedder] note: torchvision ImageNet weights exist for width_mult=1.0 "
                    f"(got {width_mult}); initializing from scratch (Kaiming). "
                    f"Set width_mult=1.0 to use pretrained weights."
                )

        backbone = mobilenet_v3_large(weights=use_weights, width_mult=width_mult)
        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Infer exact pooled feature channels dynamically for any width_mult
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 160)
            feat_c = int(self.features(dummy).shape[1])

        self.head = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(p=dropout),
            nn.Linear(feat_c, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        # Initialize BN affine for balanced initial cosine scale
        nn.init.ones_(self.head[3].weight)
        nn.init.zeros_(self.head[3].bias)

    def forward(self, card_images: torch.Tensor) -> torch.Tensor:
        """card_images: [B, 3, 224, 160] RGB float32 in [0.0, 1.0] -> [B, 128] L2-norm."""
        x = (card_images - self.input_mean) / self.input_std
        x = self.features(x)
        x = self.avgpool(x)
        x = self.head(x)
        return F.normalize(x, p=2, dim=1, eps=1e-12)


def build_embedder_from_config(cfg: dict[str, Any]) -> MobileNetV3Embedder:
    mc = cfg.get("model", {})
    return MobileNetV3Embedder(
        width_mult=float(mc.get("width_mult", 0.75)),
        embedding_dim=int(mc.get("embedding_dim", 128)),
        dropout=float(mc.get("dropout", 0.15)),
        pretrained=bool(mc.get("pretrained", False)),
        imagenet_mean=tuple(float(v) for v in mc.get("imagenet_mean", [0.485, 0.456, 0.406])),
        imagenet_std=tuple(float(v) for v in mc.get("imagenet_std", [0.229, 0.224, 0.225])),
    )
