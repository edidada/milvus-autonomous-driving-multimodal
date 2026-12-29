from __future__ import annotations

from typing import Any

import pytest

from ad_milvus import (
    EmbeddedScenario,
    MilvusScenarioStore,
    MilvusStoreConfig,
    ScenarioFilter,
    ScenarioRecord,
)
from ad_milvus.milvus_store import RECORD_OUTPUT_FIELDS


class FakeSchema:
    def __init__(self) -> None:
        self.fields: dict[str, dict[str, Any]] = {}

    def add_field(self, field_name: str, datatype: Any, **kwargs: Any) -> None:
        self.fields[field_name] = {"datatype": datatype, **kwargs}


class FakeIndexParams:
    def __init__(self) -> None:
        self.indexes: list[dict[str, Any]] = []

    def add_index(self, field_name: str, **kwargs: Any) -> None:
        self.indexes.append({"field_name": field_name, **kwargs})


class FakeMilvusClient:
    def __init__(self) -> None:
        self.collection_created = False
        self.created_collection: dict[str, Any] | None = None
        self.schema: FakeSchema | None = None
        self.index_params: FakeIndexParams | None = None
        self.loaded_collections: list[str] = []
        self.upsert_calls: list[dict[str, Any]] = []
        self.search_calls: list[dict[str, Any]] = []
        self.hybrid_calls: list[dict[str, Any]] = []
        self.delete_calls: list[dict[str, Any]] = []
        self.query_calls: list[dict[str, Any]] = []
        self.search_response: list[Any] = []
        self.hybrid_response: list[Any] = []
        self.query_response: list[dict[str, Any]] = []
        self.count_response: list[dict[str, Any]] = []

    def has_collection(self, collection_name: str) -> bool:
        return self.collection_created

    def create_schema(self, **kwargs: Any) -> FakeSchema:
        self.schema = FakeSchema()
        self.schema_options = kwargs
        return self.schema

    def prepare_index_params(self) -> FakeIndexParams:
        self.index_params = FakeIndexParams()
        return self.index_params

    def create_collection(self, **kwargs: Any) -> None:
        self.collection_created = True
        self.created_collection = kwargs

    def load_collection(self, collection_name: str, **kwargs: Any) -> None:
        self.loaded_collections.append(collection_name)

    def upsert(self, **kwargs: Any) -> dict[str, Any]:
        self.upsert_calls.append(kwargs)
        return {"upsert_count": len(kwargs["data"])}

    def search(self, **kwargs: Any) -> list[Any]:
        self.search_calls.append(kwargs)
        return self.search_response

    def hybrid_search(self, **kwargs: Any) -> list[Any]:
        self.hybrid_calls.append(kwargs)
        return self.hybrid_response

    def delete(self, **kwargs: Any) -> dict[str, Any]:
        self.delete_calls.append(kwargs)
        return {"delete_count": 2}

    def query(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.query_calls.append(kwargs)
        if kwargs.get("output_fields") == ["count(*)"]:
            return self.count_response
        if kwargs.get("offset", 0) == 0:
            return self.query_response
        return []


def _hit_row() -> dict[str, Any]:
    return {
        "id": "clip-1#1000",
        "distance": 0.91,
        "entity": {
            "clip_id": "clip-1",
            "frame_ts": 1000,
            "image_uri": "s3://ad-data/clip-1/1000.jpg",
            "caption": "雨夜隧道口施工区",
            "weather": "rainy",
            "road_type": "tunnel",
            "time_of_day": "night",
            "city": "合肥",
            "speed_kmh": 38.5,
            "risk_score": 0.94,
            "tags": "|construction|puddle|",
        },
    }


def _record() -> ScenarioRecord:
    return ScenarioRecord(
        clip_id="clip-1",
        frame_ts=1000,
        image_uri="s3://ad-data/clip-1/1000.jpg",
        caption="雨夜隧道口施工区",
        weather="rainy",
        road_type="tunnel",
        time_of_day="night",
        city="合肥",
        speed_kmh=38.5,
        risk_score=0.94,
        tags=("construction", "puddle"),
    )


def _config() -> MilvusStoreConfig:
    return MilvusStoreConfig(uri="http://milvus:19530", collection_name="ad_scenarios", dim=4)


def test_upsert_creates_schema_indexes_and_rows() -> None:
    client = FakeMilvusClient()
    store = MilvusScenarioStore(_config(), client=client)
    item = EmbeddedScenario(_record(), (0.1, 0.2, 0.3, 0.4), (0.4, 0.3, 0.2, 0.1))

    assert store.upsert([item]) == 1
    assert store.upsert([]) == 0

    assert client.created_collection is not None
    assert client.created_collection["collection_name"] == "ad_scenarios"
    assert client.created_collection["consistency_level"] == "Strong"
    assert client.schema is not None
    assert set(client.schema.fields) == {
        "id",
        "clip_id",
        "frame_ts",
        "image_uri",
        "caption",
        "weather",
        "road_type",
        "time_of_day",
        "city",
        "speed_kmh",
        "risk_score",
        "tags",
        "image_vector",
        "text_vector",
    }
    assert client.schema.fields["id"]["is_primary"] is True
    assert client.schema.fields["image_vector"]["dim"] == 4
    assert client.schema.fields["text_vector"]["dim"] == 4

    assert client.index_params is not None
    assert [index["field_name"] for index in client.index_params.indexes] == [
        "image_vector",
        "text_vector",
    ]
    for index in client.index_params.indexes:
        assert index["index_type"] == "HNSW"
        assert index["metric_type"] == "COSINE"
        assert index["params"] == {"M": 16, "efConstruction": 200}

    assert client.loaded_collections == ["ad_scenarios"]
    assert len(client.upsert_calls) == 1
    row = client.upsert_calls[0]["data"][0]
    assert client.upsert_calls[0]["collection_name"] == "ad_scenarios"
    assert row["id"] == "clip-1#1000"
    assert row["tags"] == "|construction|puddle|"
    assert row["image_vector"] == [0.1, 0.2, 0.3, 0.4]
    assert row["text_vector"] == [0.4, 0.3, 0.2, 0.1]


def test_upsert_rejects_wrong_dimension() -> None:
    client = FakeMilvusClient()
    store = MilvusScenarioStore(_config(), client=client)
    item = EmbeddedScenario(_record(), (0.1, 0.2), (0.1, 0.2))
    with pytest.raises(ValueError):
        store.upsert([item])
    assert client.upsert_calls == []


def test_search_plain_builds_milvus_expression() -> None:
    client = FakeMilvusClient()
    client.search_response = [[_hit_row()]]
    store = MilvusScenarioStore(_config(), client=client)
    scenario_filter = ScenarioFilter(weather=("rainy",), required_tags=("construction",))

    hits = store.search((0.1, 0.2, 0.3, 0.4), top_k=3, filters=scenario_filter, mode="text")

    assert len(client.search_calls) == 1
    call = client.search_calls[0]
    assert call["collection_name"] == "ad_scenarios"
    assert call["anns_field"] == "text_vector"
    assert call["filter"] == 'weather == "rainy" and tags like "%|construction|%"'
    assert call["limit"] == 3
    assert call["data"] == [[0.1, 0.2, 0.3, 0.4]]
    assert call["search_params"]["metric_type"] == "COSINE"
    assert call["search_params"]["params"]["ef"] >= 64
    assert call["output_fields"] == RECORD_OUTPUT_FIELDS

    assert len(hits) == 1
    hit = hits[0]
    assert hit.record_id == "clip-1#1000"
    assert hit.score == pytest.approx(0.91)
    assert hit.record.clip_id == "clip-1"
    assert hit.record.tags == ("construction", "puddle")
    assert hit.record.risk_score == pytest.approx(0.94)


def test_search_image_mode_and_empty_filter() -> None:
    client = FakeMilvusClient()
    client.search_response = []
    store = MilvusScenarioStore(_config(), client=client)
    assert store.search((1.0, 0.0, 0.0, 0.0), top_k=2, mode="image") == []
    call = client.search_calls[0]
    assert call["anns_field"] == "image_vector"
    assert call["filter"] == ""


def test_hybrid_search_creates_two_requests() -> None:
    client = FakeMilvusClient()
    client.hybrid_response = [[_hit_row()]]
    store = MilvusScenarioStore(_config(), client=client)
    scenario_filter = ScenarioFilter(road_type=("tunnel",))

    hits = store.search((0.4, 0.3, 0.2, 0.1), top_k=2, filters=scenario_filter, mode="hybrid")

    assert len(hits) == 1 and hits[0].record_id == "clip-1#1000"
    assert len(client.hybrid_calls) == 1
    call = client.hybrid_calls[0]
    assert call["collection_name"] == "ad_scenarios"
    assert call["limit"] == 2
    assert call["output_fields"] == RECORD_OUTPUT_FIELDS
    assert len(call["reqs"]) == 2
    assert [request.anns_field for request in call["reqs"]] == ["text_vector", "image_vector"]
    assert all(request.expr == 'road_type == "tunnel"' for request in call["reqs"])
    assert all(request.limit == 2 for request in call["reqs"])
    assert all(request.param["metric_type"] == "COSINE" for request in call["reqs"])
    assert call["ranker"] is not None


def test_search_validates_arguments() -> None:
    client = FakeMilvusClient()
    store = MilvusScenarioStore(_config(), client=client)
    with pytest.raises(ValueError):
        store.search((0.1, 0.2), top_k=2)
    with pytest.raises(ValueError):
        store.search((0.1, 0.2, 0.3, 0.4), top_k=0)
    with pytest.raises(ValueError):
        store.search((0.1, 0.2, 0.3, 0.4), mode="invalid")
    assert client.search_calls == [] and client.hybrid_calls == []


def test_delete_scan_and_count() -> None:
    client = FakeMilvusClient()
    row = _hit_row()["entity"]
    client.query_response = [row]
    client.count_response = [{"count(*)": 7}]
    store = MilvusScenarioStore(_config(), client=client)

    assert store.delete_clip('clip"1') == 2
    assert client.delete_calls[0]["collection_name"] == "ad_scenarios"
    assert client.delete_calls[0]["filter"] == 'clip_id == "clip\\"1"'

    records = store.scan()
    assert [record.record_id for record in records] == ["clip-1#1000"]
    assert records[0].tags == ("construction", "puddle")
    assert client.query_calls[0]["output_fields"] == RECORD_OUTPUT_FIELDS

    assert store.count() == 7
    assert client.query_calls[1]["output_fields"] == ["count(*)"]


def test_empty_scan_and_count() -> None:
    client = FakeMilvusClient()
    store = MilvusScenarioStore(_config(), client=client)
    assert store.scan() == []
    assert store.count() == 0


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        MilvusStoreConfig(collection_name=" ")
    with pytest.raises(ValueError):
        MilvusStoreConfig(dim=0)
    with pytest.raises(ValueError):
        MilvusStoreConfig(page_size=0)