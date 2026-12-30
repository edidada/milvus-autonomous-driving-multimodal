from __future__ import annotations

import pytest

from ad_milvus import (
    HashingEmbedder,
    InMemoryScenarioStore,
    MilvusScenarioStore,
    MilvusStoreConfig,
    ScenarioIndexer,
    ScenarioRecord,
    StoreError,
    available_embedders,
    create_embedder,
    register_embedder,
)
from ad_milvus.config import Settings


def _records(count: int) -> list[ScenarioRecord]:
    return [
        ScenarioRecord(
            clip_id=f"clip-{index}",
            frame_ts=index * 1000,
            image_uri=f"images/{index}.jpg",
            caption=f"雨夜城市道路场景 {index}",
            weather="rainy",
            road_type="urban",
            time_of_day="night",
            tags=("car",),
        )
        for index in range(count)
    ]


class _CountingStore(InMemoryScenarioStore):
    def __init__(self) -> None:
        super().__init__()
        self.upsert_batch_sizes: list[int] = []

    def upsert(self, items):
        self.upsert_batch_sizes.append(len(items))
        return super().upsert(items)


class _NoBatchEmbedder:
    """Minimal Embedder implementation without optional batch helpers."""

    def __init__(self, dim: int = 8) -> None:
        self._inner = HashingEmbedder(dim)

    @property
    def dim(self) -> int:
        return self._inner.dim

    def encode_text(self, text: str) -> list[float]:
        return self._inner.encode_text(text)

    def encode_scene(self, record: ScenarioRecord) -> list[float]:
        return self._inner.encode_scene(record)


def test_embedder_registry_supports_plugins_and_validation() -> None:
    assert "hashing" in available_embedders()
    assert "siglip" in available_embedders()
    assert create_embedder("hashing", dim=16).dim == 16
    assert create_embedder("hash", dim=8).dim == 8
    with pytest.raises(ValueError):
        create_embedder("does-not-exist")
    with pytest.raises(ValueError):
        register_embedder("hashing", lambda **_: HashingEmbedder(8))

    class _PluginEmbedder(HashingEmbedder):
        pass

    register_embedder(
        "plugin_test",
        lambda *, dim, **_: _PluginEmbedder(dim=dim),
        default_dim=12,
    )
    assert create_embedder("plugin_test").dim == 12


def test_indexer_streams_in_bounded_batches() -> None:
    store = _CountingStore()
    indexer = ScenarioIndexer(store, HashingEmbedder(dim=16), batch_size=2)
    assert indexer.batch_size == 2
    total = indexer.index(iter(_records(5)))
    assert total == 5
    assert store.count() == 5
    assert store.upsert_batch_sizes == [2, 2, 1]


def test_indexer_falls_back_for_single_item_embedder() -> None:
    store = InMemoryScenarioStore()
    total = ScenarioIndexer(store, _NoBatchEmbedder(), batch_size=4).index(_records(3))
    assert total == 3
    assert store.count() == 3


def test_settings_industrial_env_options() -> None:
    settings = Settings.from_env(
        {
            "AD_SEARCH_MODE": "text",
            "AD_INGEST_BATCH_SIZE": "32",
            "AD_MILVUS_MAX_RETRIES": "0",
            "AD_MILVUS_RETRY_BACKOFF_SECONDS": "0",
            "AD_LOG_LEVEL": "debug",
            "AD_EMBEDDER_MODEL": "org/custom-model",
        }
    )
    assert settings.search_mode == "text"
    assert settings.ingest_batch_size == 32
    assert settings.milvus_max_retries == 0
    assert settings.milvus_retry_backoff_seconds == 0.0
    assert settings.log_level == "DEBUG"
    assert settings.effective_embedder_model == "org/custom-model"
    with pytest.raises(ValueError):
        Settings.from_env({"AD_SEARCH_MODE": "invalid"})
    with pytest.raises(ValueError):
        Settings.from_env({"AD_INGEST_BATCH_SIZE": "0"})
    with pytest.raises(ValueError):
        Settings.from_env({"AD_MILVUS_MAX_RETRIES": "-1"})
    with pytest.raises(ValueError):
        Settings.from_env({"AD_LOG_LEVEL": "verbose"})


class _FlakyClient:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.attempts = 0

    def search(self, **kwargs):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise RuntimeError("transient")
        return []


def test_milvus_store_retries_transient_failures() -> None:
    client = _FlakyClient(failures=2)
    config = MilvusStoreConfig(dim=4, max_retries=2, retry_backoff_seconds=0.0)
    store = MilvusScenarioStore(config, client=client)
    assert store.search((0.1, 0.2, 0.3, 0.4), top_k=2, mode="text") == []
    assert client.attempts == 3

    always_fail = _FlakyClient(failures=10)
    store = MilvusScenarioStore(
        MilvusStoreConfig(dim=4, max_retries=1, retry_backoff_seconds=0.0),
        client=always_fail,
    )
    with pytest.raises(StoreError):
        store.search((0.1, 0.2, 0.3, 0.4), top_k=2, mode="text")
    assert always_fail.attempts == 2