"""Unit tests for Phase 3 embedder, baked-in normalization, quantization, and USearch binary parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from usearch.index import Index, MetricKind, ScalarKind

from embedder.benchmark_real_photos import DualUSearchStore
from embedder.card_cache import compute_visual_class_key, make_usearch_key
from embedder.model_mobilenetv3 import (
    EMBEDDING_I8_SCALE,
    MobileNetV3Embedder,
    quantize_embedding_i8,
)


def test_embedder_output_shape_and_l2_norm() -> None:
    model = MobileNetV3Embedder(width_mult=0.75, embedding_dim=128).eval()
    x = torch.rand(2, 3, 224, 160)
    with torch.no_grad():
        emb = model(x)
    assert emb.shape == (2, 128)
    norms = torch.norm(emb, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_i8_quantization_symmetry_and_bounds() -> None:
    v = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
    q = quantize_embedding_i8(v, scale=EMBEDDING_I8_SCALE)
    assert q.dtype == np.int8
    assert q.tolist() == [-127, -64, 0, 64, 127]
    # Verify exact symmetry (never emits -128)
    assert int(q.min()) >= -127 and int(q.max()) <= 127


def test_visual_class_key_groups_same_art_same_frame() -> None:
    c1 = {
        "id": "aaa",
        "illustration_id": "art-1",
        "frame": "2015",
        "border_color": "black",
        "frame_effects": ["legendary"],
    }
    c2 = {
        "id": "bbb",
        "illustration_id": "art-1",
        "frame": "2015",
        "border_color": "black",
        "frame_effects": ["legendary"],
    }
    c_borderless = {**c2, "border_color": "borderless"}
    assert compute_visual_class_key(c1, 0) == compute_visual_class_key(c2, 0)
    assert compute_visual_class_key(c1, 0) != compute_visual_class_key(c_borderless, 0)
    assert compute_visual_class_key(c1, 0) != compute_visual_class_key(c1, 1)


def test_usearch_mmap_roundtrip_and_dual_search_with_dfc_keys(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    def unit_i8() -> np.ndarray:
        v = rng.normal(size=128).astype(np.float32)
        v /= np.linalg.norm(v)
        return quantize_embedding_i8(v)

    v_front = unit_i8()
    v_back = unit_i8()
    v_delta = unit_i8()

    base = Index(ndim=128, metric=MetricKind.Cos, dtype=ScalarKind.I8, connectivity=16)
    k_front = make_usearch_key(42, 0)
    k_back = make_usearch_key(42, 1)
    base.add(k_front, v_front)
    base.add(k_back, v_back)
    base_path = tmp_path / "catalog_base.usearch"
    base.save(str(base_path))

    delta = Index(ndim=128, metric=MetricKind.Cos, dtype=ScalarKind.I8, connectivity=16)
    k_delta = make_usearch_key(999, 0)
    delta.add(k_delta, v_delta)
    delta_path = tmp_path / "catalog_delta.usearch"
    delta.save(str(delta_path))

    store = DualUSearchStore(base_path, delta_path)
    hits_back = store.search_topk(v_back, k=2)
    assert hits_back[0][0] == k_back
    assert (hits_back[0][0] >> 1) == 42 and (hits_back[0][0] & 1) == 1
    assert hits_back[0][1] > 0.99

    hits_delta = store.search_topk(v_delta, k=2)
    assert hits_delta[0][0] == k_delta
    assert (hits_delta[0][0] >> 1) == 999
