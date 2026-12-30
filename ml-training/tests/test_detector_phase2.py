"""Unit tests for Phase 2 detector architecture, half-turn-invariant WingLoss, visibility rules, and export contract."""

from __future__ import annotations

import numpy as np
import torch

from detector.eval_detector import _corner_nme, compute_metrics
from detector.losses import convexity_penalty, quad_corner_loss
from detector.model_yolox_quad import YOLOXQuad, YOLOXQuadExportWrapper
from synthetic_gen.binder_compositor import _compute_card_visibility


def test_model_and_export_tensor_contract() -> None:
    model = YOLOXQuad(variant="tiny", backbone="cspdarknet", input_size=512).eval()
    wrapper = YOLOXQuadExportWrapper(model).eval()
    x = torch.rand(1, 3, 512, 512)
    with torch.no_grad():
        obj_scores, box_quads = wrapper(x)
    assert obj_scores.shape == (1, 5376, 1)
    assert box_quads.shape == (1, 5376, 12)
    assert float(obj_scores.min()) >= 0.0
    assert float(obj_scores.max()) <= 1.0
    assert torch.isfinite(box_quads).all()


def test_half_turn_invariant_quad_loss_has_zero_jump_at_180_deg() -> None:
    gt = torch.tensor([[100.0, 80.0, 226.0, 80.0, 226.0, 256.0, 100.0, 256.0]])
    gt_180 = torch.cat([gt[:, 4:8], gt[:, 0:4]], dim=-1)
    loss_same = quad_corner_loss(gt, gt, mode="half_turn_invariant")
    loss_180 = quad_corner_loss(gt_180, gt, mode="half_turn_invariant")
    assert float(loss_same.item()) < 1e-5
    assert float(loss_180.item()) < 1e-5


def test_convexity_penalty_prefers_clockwise_quad() -> None:
    good = torch.tensor([[100.0, 80.0, 226.0, 80.0, 226.0, 256.0, 100.0, 256.0]])
    bowtie = torch.tensor([[100.0, 80.0, 226.0, 256.0, 226.0, 80.0, 100.0, 256.0]])
    assert float(convexity_penalty(good).item()) == 0.0
    assert float(convexity_penalty(bowtie).item()) > 0.0


def test_crop_edge_visibility_rule_drops_heavily_cropped_cards() -> None:
    # Full card inside frame -> keep
    full = np.array([[50, 50], [150, 50], [150, 190], [50, 190]], dtype=np.float32)
    keep, vis, _ = _compute_card_visibility(full, canvas_size=512, min_visibility=0.45)
    assert keep is True and vis > 0.99

    # Card mostly outside right edge (<45% visible) -> drop
    cropped = np.array([[470, 50], [590, 50], [590, 190], [470, 190]], dtype=np.float32)
    keep2, vis2, _ = _compute_card_visibility(cropped, canvas_size=512, min_visibility=0.45)
    assert keep2 is False and vis2 < 0.45


def test_eval_metrics_perfect_match_with_180_flip() -> None:
    gt_b = np.array([[100.0, 80.0, 226.0, 256.0]], dtype=np.float32)
    gt_q = np.array([[100.0, 80.0, 226.0, 80.0, 226.0, 256.0, 100.0, 256.0]], dtype=np.float32)
    pred_q_180 = np.concatenate([gt_q[:, 4:8], gt_q[:, 0:4]], axis=-1)
    assert _corner_nme(pred_q_180[0], gt_q[0], half_turn_invariant=True) == 0.0
    m = compute_metrics([(gt_b, np.array([0.95], dtype=np.float32), pred_q_180)], [(gt_b, gt_q)])
    assert m["map50"] == 1.0
    assert m["recall"] == 1.0
    assert m["corner_nme"] == 0.0
