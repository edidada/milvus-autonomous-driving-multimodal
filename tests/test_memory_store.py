from __future__ import annotations

import pytest

from ad_milvus import (
    EmbeddedScenario,
    InMemoryScenarioStore,
    ScenarioFilter,
    ScenarioIndexer,
    ScenarioRecord,
    ScenarioRetriever,
)


def test_index_and_count(memory_store: InMemoryScenarioStore) -> None:
    assert memory_store.count() == 4
    assert len(memory_store.scan()) == 4
    assert [record.clip_id for record in memory_store.scan()] == sorted(
        ["clip-rain", "clip-rain-2", "clip-snow", "clip-sunny"]
    )


def test_upsert_replaces_by_record_id(records: list[ScenarioRecord], embedder) -> None:
    store = InMemoryScenarioStore()
    indexer = ScenarioIndexer(store, embedder)
    assert indexer.index(records[:1]) == 1
    assert indexer.index(records[:1]) == 1
    assert store.count() == 1


def test_upsert_dimension_checks() -> None:
    store = InMemoryScenarioStore()
    record = ScenarioRecord(clip_id="c", frame_ts=1, image_uri="", caption="x")
    with pytest.raises(ValueError):
        store.upsert([EmbeddedScenario(record, (1.0, 0.0), (1.0,))])
    store.upsert([EmbeddedScenario(record, (1.0, 0.0), (1.0, 0.0))])
    with pytest.raises(ValueError):
        store.search((1.0, 0.0, 0.0), mode="text")


def test_retriever_filters_and_ranks_scenario(memory_store: InMemoryScenarioStore, embedder) -> None:
    retriever = ScenarioRetriever(memory_store, embedder)
    result = retriever.search("雨夜隧道口的施工区", top_k=5)
    assert result.parsed.filters.weather == ("rainy",)
    assert result.parsed.filters.road_type == ("tunnel",)
    assert result.parsed.filters.required_tags == ("construction",)
    assert result.hits
    assert result.hits[0].record.clip_id == "clip-rain"
    assert result.hits[0].record_id == "clip-rain#1000"
    assert all(hit.record.weather == "rainy" for hit in result.hits)
    assert all("construction" in hit.record.tags for hit in result.hits)


def test_retriever_respects_top_k(memory_store: InMemoryScenarioStore, embedder) -> None:
    retriever = ScenarioRetriever(memory_store, embedder)
    result = retriever.search("车辆", top_k=2)
    assert len(result.hits) == 2
    assert result.hits[0].score >= result.hits[1].score


def test_retriever_structured_tag_filter(memory_store: InMemoryScenarioStore, embedder) -> None:
    retriever = ScenarioRetriever(memory_store, embedder)
    result = retriever.search("行人", top_k=5, filters=ScenarioFilter(required_tags=("pedestrian",)))
    assert len(result.hits) == 1
    assert result.hits[0].record.clip_id == "clip-sunny"


def test_search_modes(memory_store: InMemoryScenarioStore, embedder) -> None:
    vector = embedder.encode_text("雨夜隧道口施工")
    text_hits = memory_store.search(vector, top_k=3, mode="text")
    image_hits = memory_store.search(vector, top_k=3, mode="image")
    hybrid_hits = memory_store.search(vector, top_k=3, mode="hybrid")
    assert text_hits[0].record_id == image_hits[0].record_id == hybrid_hits[0].record_id
    assert len(hybrid_hits) == 3
    with pytest.raises(ValueError):
        memory_store.search(vector, top_k=3, mode="unknown")
    with pytest.raises(ValueError):
        memory_store.search(vector, top_k=0, mode="text")


def test_delete_clip_removes_all_frames(records: list[ScenarioRecord], embedder) -> None:
    store = InMemoryScenarioStore()
    frame_two = ScenarioRecord(
        clip_id="clip-rain",
        frame_ts=2000,
        image_uri="s3://ad-data/clip-rain/2000.jpg",
        caption="雨夜隧道口施工区锥桶倒地",
        weather="rainy",
        road_type="tunnel",
        time_of_day="night",
        tags=("construction", "obstacle"),
    )
    ScenarioIndexer(store, embedder).index([*records, frame_two])
    assert store.count() == 5
    assert store.delete_clip("clip-rain") == 2
    assert store.count() == 3
    assert store.delete_clip("missing") == 0