"""Clean PyTorch implementation of YOLOX-Quad (Apache 2.0 — no legacy yolox or Ultralytics AGPL).

Tensor contract for export (see docs/architecture/detector-contract.md):
  - Input:  images     [1, 3, 512, 512] float32 RGB normalized to [0, 1] (NHWC in LiteRT)
  - Output: obj_scores [1, 5376, 1]     sigmoid objectness probability in [0, 1]
            box_quads  [1, 5376, 12]    [cx, cy, w, h, x0, y0, x1, y1, x2, y2, x3, y3] / 512.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelSpec:
    depth: float
    width: float


VARIANT_SPECS: dict[str, ModelSpec] = {
    "tiny": ModelSpec(depth=0.33, width=0.375),
    "s": ModelSpec(depth=0.33, width=0.50),
    "nano": ModelSpec(depth=0.33, width=0.25),
}


def _make_divisible(v: float, divisor: int = 8) -> int:
    return max(divisor, int(math.ceil(v / divisor) * divisor))


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU (fully supported by LiteRT INT8)."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        k: int = 1,
        s: int = 1,
        g: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        p = (k - 1) // 2
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """Depthwise separable conv block for lightweight mobile heads."""

    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1) -> None:
        super().__init__()
        self.dw = ConvBNAct(in_c, in_c, k=k, s=s, g=in_c)
        self.pw = ConvBNAct(in_c, out_c, k=1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class Bottleneck(nn.Module):
    def __init__(self, c: int, shortcut: bool = True, expansion: float = 0.5) -> None:
        super().__init__()
        hid = int(c * expansion)
        self.cv1 = ConvBNAct(c, hid, k=1, s=1)
        self.cv2 = ConvBNAct(hid, c, k=3, s=1)
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class CSPLayer(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        n: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hid = int(out_c * expansion)
        self.cv1 = ConvBNAct(in_c, hid, k=1)
        self.cv2 = ConvBNAct(in_c, hid, k=1)
        self.cv3 = ConvBNAct(2 * hid, out_c, k=1)
        self.m = nn.Sequential(*[Bottleneck(hid, shortcut=shortcut, expansion=1.0) for _ in range(n)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.m(self.cv1(x))
        x2 = self.cv2(x)
        return self.cv3(torch.cat((x1, x2), dim=1))


class SPPBottleneck(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernels: tuple[int, ...] = (5, 9, 13)) -> None:
        super().__init__()
        hid = in_c // 2
        self.cv1 = ConvBNAct(in_c, hid, k=1)
        self.m = nn.ModuleList([nn.MaxPool2d(k, stride=1, padding=k // 2) for k in kernels])
        self.cv2 = ConvBNAct(hid * (len(kernels) + 1), out_c, k=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], dim=1))


class CSPDarknetBackbone(nn.Module):
    """LiteRT-friendly CSPDarknet backbone using stride-2 conv stem (no Focus Slice ops)."""

    def __init__(self, depth: float, width: float) -> None:
        super().__init__()
        c_base = _make_divisible(64 * width)
        c2 = c_base * 2
        c3 = c_base * 4
        c4 = c_base * 8
        c5 = c_base * 16
        d = lambda n: max(1, round(n * depth))

        # Stride-2 conv stem is faster and cleaner in INT8 XNNPACK/GPU than Focus Slice+Concat
        self.stem = ConvBNAct(3, c_base, k=3, s=2)
        self.dark2 = nn.Sequential(
            ConvBNAct(c_base, c2, k=3, s=2),
            CSPLayer(c2, c2, n=d(3)),
        )
        self.dark3 = nn.Sequential(
            ConvBNAct(c2, c3, k=3, s=2),
            CSPLayer(c3, c3, n=d(9)),
        )
        self.dark4 = nn.Sequential(
            ConvBNAct(c3, c4, k=3, s=2),
            CSPLayer(c4, c4, n=d(9)),
        )
        self.dark5 = nn.Sequential(
            ConvBNAct(c4, c5, k=3, s=2),
            SPPBottleneck(c5, c5),
            CSPLayer(c5, c5, n=d(3), shortcut=False),
        )
        self.out_channels = (c3, c4, c5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.dark2(x)
        p3 = self.dark3(x)   # stride 8
        p4 = self.dark4(p3)  # stride 16
        p5 = self.dark5(p4)  # stride 32
        return p3, p4, p5


class MobileNetV3Backbone(nn.Module):
    """Optional torchvision MobileNetV3-Large backbone (BSD-3-Clause) with optional pretrained weights."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        net = mobilenet_v3_large(weights=weights)
        feats = list(net.features.children())
        # Tap stride 8 (idx 6 -> 40ch), stride 16 (idx 12 -> 112ch), stride 32 (idx 16 -> 960ch)
        self.stage1 = nn.Sequential(*feats[:7])
        self.stage2 = nn.Sequential(*feats[7:13])
        self.stage3 = nn.Sequential(*feats[13:])
        self.out_channels = (40, 112, 960)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3 = self.stage1(x)
        p4 = self.stage2(p3)
        p5 = self.stage3(p4)
        return p3, p4, p5


class PAFPN(nn.Module):
    """Path Aggregation Feature Pyramid Network over P3/8, P4/16, P5/32."""

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        depth: float,
        out_c: int,
    ) -> None:
        super().__init__()
        c3, c4, c5 = in_channels
        n = max(1, round(3 * depth))

        self.lat_p5 = ConvBNAct(c5, c4, k=1)
        self.c3_p4 = CSPLayer(c4 * 2, c4, n=n, shortcut=False)

        self.lat_p4 = ConvBNAct(c4, c3, k=1)
        self.c3_p3 = CSPLayer(c3 * 2, out_c, n=n, shortcut=False)

        self.bu_p3 = ConvBNAct(out_c, out_c, k=3, s=2)
        self.c3_n4 = CSPLayer(out_c + c3, out_c, n=n, shortcut=False)

        self.bu_p4 = ConvBNAct(out_c, out_c, k=3, s=2)
        self.c3_n5 = CSPLayer(out_c + c4, out_c, n=n, shortcut=False)

    def forward(
        self,
        feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3, p4, p5 = feats

        fpn_p5 = self.lat_p5(p5)
        up_p5 = F.interpolate(fpn_p5, scale_factor=2.0, mode="nearest")
        fpn_p4 = self.c3_p4(torch.cat([up_p5, p4], dim=1))

        fpn_p4_red = self.lat_p4(fpn_p4)
        up_p4 = F.interpolate(fpn_p4_red, scale_factor=2.0, mode="nearest")
        out_p3 = self.c3_p3(torch.cat([up_p4, p3], dim=1))

        down_p3 = self.bu_p3(out_p3)
        out_p4 = self.c3_n4(torch.cat([down_p3, fpn_p4_red], dim=1))

        down_p4 = self.bu_p4(out_p4)
        out_p5 = self.c3_n5(torch.cat([down_p4, fpn_p5], dim=1))
        return out_p3, out_p4, out_p5


class DecoupledQuadHead(nn.Module):
    """Anchor-free decoupled head predicting:
      - obj logit (1)
      - box center/size offsets (4)
      - 4 canonical corner offsets relative to anchor center (8: x0,y0..x3,y3)
    """

    def __init__(self, in_c: int, feat_c: int, num_levels: int = 3) -> None:
        super().__init__()
        self.stems = nn.ModuleList()
        self.obj_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.box_preds = nn.ModuleList()
        self.quad_preds = nn.ModuleList()

        for _ in range(num_levels):
            self.stems.append(ConvBNAct(in_c, feat_c, k=1))
            self.obj_convs.append(
                nn.Sequential(DWConv(feat_c, feat_c, k=3), DWConv(feat_c, feat_c, k=3))
            )
            self.reg_convs.append(
                nn.Sequential(DWConv(feat_c, feat_c, k=3), DWConv(feat_c, feat_c, k=3))
            )
            self.obj_preds.append(nn.Conv2d(feat_c, 1, kernel_size=1))
            self.box_preds.append(nn.Conv2d(feat_c, 4, kernel_size=1))
            self.quad_preds.append(nn.Conv2d(feat_c, 8, kernel_size=1))

        self._init_biases()

    def _init_biases(self, prior_prob: float = 0.01) -> None:
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        for m in self.obj_preds:
            nn.init.constant_(m.bias, bias_val)
        for m in self.box_preds:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        for m in self.quad_preds:
            nn.init.zeros_(m.weight)
            # Mild initial rectangle prior around anchor center: TL(-1,-1.4), TR(1,-1.4), BR(1,1.4), BL(-1,1.4)
            m.bias.data.copy_(torch.tensor([-1.0, -1.4, 1.0, -1.4, 1.0, 1.4, -1.0, 1.4]))

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        obj_outs: list[torch.Tensor] = []
        box_outs: list[torch.Tensor] = []
        quad_outs: list[torch.Tensor] = []
        for idx, x in enumerate(features):
            x = self.stems[idx](x)
            obj_f = self.obj_convs[idx](x)
            reg_f = self.reg_convs[idx](x)
            obj_outs.append(self.obj_preds[idx](obj_f))
            box_outs.append(self.box_preds[idx](reg_f))
            quad_outs.append(self.quad_preds[idx](reg_f))
        return obj_outs, box_outs, quad_outs


class YOLOXQuad(nn.Module):
    """YOLOX-Quad multi-card detector with static anchor-grid decoding for LiteRT INT8."""

    def __init__(
        self,
        variant: str = "tiny",
        backbone: str = "cspdarknet",
        pretrained_backbone: bool = False,
        input_size: int = 512,
        strides: tuple[int, ...] = (8, 16, 32),
    ) -> None:
        super().__init__()
        if variant not in VARIANT_SPECS:
            raise ValueError(f"Unsupported variant '{variant}'. Choose from {list(VARIANT_SPECS)}")
        if input_size % max(strides) != 0:
            raise ValueError(f"input_size={input_size} must be divisible by {max(strides)}")

        spec = VARIANT_SPECS[variant]
        self.variant = variant
        self.input_size = input_size
        self.strides = strides

        if backbone == "cspdarknet":
            self.backbone: nn.Module = CSPDarknetBackbone(spec.depth, spec.width)
            in_channels = self.backbone.out_channels
        elif backbone == "mobilenetv3_large":
            self.backbone = MobileNetV3Backbone(pretrained=pretrained_backbone)
            in_channels = self.backbone.out_channels
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'")

        neck_c = _make_divisible(256 * spec.width)
        self.neck = PAFPN(in_channels, depth=spec.depth, out_c=neck_c)
        self.head = DecoupledQuadHead(neck_c, feat_c=neck_c, num_levels=len(strides))

        # Precompute static anchor grid buffers (no dynamic arange/meshgrid during export!)
        grids = []
        stride_vals = []
        for s in strides:
            g = input_size // s
            yy, xx = torch.meshgrid(
                torch.arange(g, dtype=torch.float32),
                torch.arange(g, dtype=torch.float32),
                indexing="ij",
            )
            grid = torch.stack((xx, yy), dim=-1).view(1, g * g, 2)
            grids.append(grid)
            stride_vals.append(torch.full((1, g * g, 1), float(s), dtype=torch.float32))

        self.register_buffer("anchor_grid", torch.cat(grids, dim=1), persistent=False)
        self.register_buffer("anchor_stride", torch.cat(stride_vals, dim=1), persistent=False)

    def decode_outputs(
        self,
        obj_outs: list[torch.Tensor],
        box_outs: list[torch.Tensor],
        quad_outs: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decodes multi-scale heads into pixel coordinates at `input_size`.

        Returns:
          obj_logits: [B, N, 1]
          boxes_px:   [B, N, 4]  (cx, cy, w, h) in pixels
          quads_px:   [B, N, 8]  (x0, y0, x1, y1, x2, y2, x3, y3) in pixels
        """
        bsz = obj_outs[0].shape[0]
        obj_flat = torch.cat([o.permute(0, 2, 3, 1).reshape(bsz, -1, 1) for o in obj_outs], dim=1)
        box_flat = torch.cat([b.permute(0, 2, 3, 1).reshape(bsz, -1, 4) for b in box_outs], dim=1)
        quad_flat = torch.cat([q.permute(0, 2, 3, 1).reshape(bsz, -1, 8) for q in quad_outs], dim=1)

        grid = self.anchor_grid.to(device=box_flat.device, dtype=box_flat.dtype)
        stride = self.anchor_stride.to(device=box_flat.device, dtype=box_flat.dtype)

        cxcy = (box_flat[..., :2] + grid + 0.5) * stride
        # Clamp exp exponent to avoid overflow on untrained or extreme inputs
        wh = torch.exp(torch.clamp(box_flat[..., 2:4], min=-6.0, max=6.0)) * stride
        boxes_px = torch.cat([cxcy, wh], dim=-1)

        # Quad offsets predicted in stride units around the anchor cell center
        anchor_center_4 = (grid + 0.5).repeat(1, 1, 4)
        quads_px = (quad_flat + anchor_center_4) * stride
        return obj_flat, boxes_px, quads_px

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        neck_feats = self.neck(feats)
        obj_outs, box_outs, quad_outs = self.head(neck_feats)
        return self.decode_outputs(obj_outs, box_outs, quad_outs)


class YOLOXQuadExportWrapper(nn.Module):
    """Static-shape export wrapper matching docs/architecture/detector-contract.md.

    Returns 2 normalized tensors ideal for per-tensor INT8 quantization:
      - obj_scores: [B, N, 1]  in [0, 1]
      - box_quads:  [B, N, 12] normalized by input_size
    """

    def __init__(self, model: YOLOXQuad) -> None:
        super().__init__()
        self.model = model
        self.inv_size = 1.0 / float(model.input_size)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        obj_logits, boxes_px, quads_px = self.model(images)
        obj_scores = torch.sigmoid(obj_logits)
        box_quads = torch.cat([boxes_px, quads_px], dim=-1) * self.inv_size
        return obj_scores, box_quads


def build_model_from_config(cfg: dict) -> YOLOXQuad:
    m = cfg.get("model", {})
    return YOLOXQuad(
        variant=m.get("variant", "tiny"),
        backbone=m.get("backbone", "cspdarknet"),
        pretrained_backbone=bool(m.get("pretrained_backbone", False)),
        input_size=int(m.get("input_size", 512)),
        strides=tuple(int(s) for s in m.get("strides", [8, 16, 32])),
    )
