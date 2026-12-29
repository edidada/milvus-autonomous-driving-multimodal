from __future__ import annotations

import pytest

from ad_milvus import (
    HashingEmbedder,
    InMemoryScenarioStore,
    ScenarioIndexer,
    ScenarioRecord,
    ScenarioRetriever,
)
from ad_milvus.auto_label import AutoLabeler


def _record(clip_id: str, frame_ts: int, caption: str, **overrides) -> ScenarioRecord:
    data = {
        "clip_id": clip_id,
        "frame_ts": frame_ts,
        "image_uri": f"s3://ad-data/{clip_id}/{frame_ts}.jpg",
        "caption": caption,
        "weather": "rainy",
        "road_type": "tunnel",
        "time_of_day": "night",
        "city": "合肥",
        "speed_kmh": 35.0,
        "risk_score": 0.8,
        "tags": ("construction",),
    }
    data.update(overrides)
    return ScenarioRecord(**data)


@pytest.fixture()
def labeler() -> AutoLabeler:
    embedder = HashingEmbedder(dim=128)
    store = InMemoryScenarioStore()
    records = [
        _record("c1", 1, "雨夜隧道口施工区锥桶占道，车辆减速绕行"),
        _record("c2", 2, "雨夜隧道口施工区灯光昏暗，锥桶排列引流"),
        _record("c3", 3, "雨夜隧道口施工区域封闭车道，锥桶提示绕行"),
        _record(
            "c4",
            4,
            "晴天城市道路路口行人横穿，车辆礼让",
            weather="sunny",
            road_type="urban",
            time_of_day="day",
            tags=("pedestrian",),
        ),
        _record(
            "c5",
            5,
            "晴天市区道路电动车逆行，路口车辆减速",
            weather="sunny",
            road_type="urban",
            time_of_day="day",
            tags=("cyclist",),
        ),
    ]
    ScenarioIndexer(store, embedder).index(records)
    return AutoLabeler(ScenarioRetriever(store, embedder), top_k=3, min_share=0.5)


def test_auto_labeler_votes_on_neighbors(labeler: AutoLabeler) -> None:
    result = labeler.suggest("雨夜隧道口施工区锥桶占道")
    assert result.tags == ("construction",)
    assert result.weather == "rainy"
    assert result.road_type == "tunnel"
    assert result.time_of_day == "night"
    assert result.confidence >= 0.5
    assert len(result.neighbor_ids) == 3


def test_auto_labeler_returns_empty_on_empty_store() -> None:
    embedder = HashingEmbedder(dim=32)
    store = InMemoryScenarioStore()
    labeler = AutoLabeler(ScenarioRetriever(store, embedder), top_k=3)
    result = labeler.suggest("雨夜隧道口施工区")
    assert result.tags == ()
    assert result.weather is None
    assert result.confidence == 0.0
    assert result.neighbor_ids == ()


def test_auto_labeler_validation() -> None:
    embedder = HashingEmbedder(dim=32)
    retriever = ScenarioRetriever(InMemoryScenarioStore(), embedder)
    with pytest.raises(ValueError):
        AutoLabeler(retriever, top_k=0)
    with pytest.raises(ValueError):
        AutoLabeler(retriever, min_share=0.0)
    labeler = AutoLabeler(retriever, top_k=2)
    with pytest.raises(ValueError):
        labeler.suggest("   ")