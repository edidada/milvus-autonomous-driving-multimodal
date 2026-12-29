from __future__ import annotations

import math

import pytest

from ad_milvus import HashingEmbedder, ScenarioRecord
from ad_milvus.memory_store import cosine_similarity


def test_embedding_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(dim=32)
    first = embedder.encode_text("雨夜隧道口施工区")
    second = embedder.encode_text("雨夜隧道口施工区")
    assert first == second
    assert len(first) == 32
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0, rel_tol=1e-9)


def test_similar_scene_scores_higher_than_unrelated() -> None:
    embedder = HashingEmbedder(dim=128)
    query = embedder.encode_text("雨夜隧道口的施工区")
    similar = embedder.encode_text("雨夜隧道口施工区，锥桶占道，车辆减速绕行")
    unrelated = embedder.encode_text("晴天城市道路路口行人横穿")
    assert cosine_similarity(query, similar) > cosine_similarity(query, unrelated)


def test_empty_text_yields_zero_vector() -> None:
    embedder = HashingEmbedder(dim=16)
    assert embedder.encode_text("") == [0.0] * 16


def test_encode_scene_includes_metadata() -> None:
    embedder = HashingEmbedder(dim=64)
    record = ScenarioRecord(
        clip_id="clip-1",
        frame_ts=1000,
        image_uri="s3://bucket/1.jpg",
        caption="隧道口车辆减速",
        weather="rainy",
        road_type="tunnel",
        time_of_day="night",
        tags=("construction",),
    )
    vector = embedder.encode_scene(record)
    assert len(vector) == 64
    assert any(value != 0.0 for value in vector)
    assert embedder.encode_scene(record) == vector


def test_invalid_dim() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)