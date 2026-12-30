"""Milvus backend: collection schema, HNSW indexes and hybrid retrieval."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence, TypeVar

from .errors import ConfigurationError, DataValidationError, StoreError
from .filters import ScenarioFilter, escape_milvus_string
from .models import ScenarioRecord
from .store import (
    EmbeddedScenario,
    SearchHit,
    validate_mode,
    validate_top_k,
    validate_vector,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

RECORD_OUTPUT_FIELDS = [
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
]
VECTOR_FIELDS = ("image_vector", "text_vector")


@dataclass(frozen=True)
class MilvusStoreConfig:
    uri: str = "http://localhost:19530"
    token: str = ""
    collection_name: str = "ad_scenarios"
    dim: int = 64
    metric_type: str = "COSINE"
    hnsw_m: int = 16
    ef_construction: int = 200
    consistency_level: str = "Strong"
    page_size: int = 1000
    rrf_k: int = 60
    max_retries: int = 2
    retry_backoff_seconds: float = 0.5

    def __post_init__(self) -> None:
        if not self.collection_name.strip():
            raise ConfigurationError("collection_name must not be empty")
        if self.dim <= 0:
            raise ConfigurationError("dim must be a positive integer")
        if self.page_size <= 0:
            raise ConfigurationError("page_size must be a positive integer")
        if self.max_retries < 0:
            raise ConfigurationError("max_retries must be >= 0")
        if self.retry_backoff_seconds < 0:
            raise ConfigurationError(
                "retry_backoff_seconds must be >= 0"
            )


class MilvusScenarioStore:
    """Resilient wrapper around ``pymilvus.MilvusClient``.

    Transient client failures are retried with exponential backoff
    (``max_retries``/``retry_backoff_seconds``), while validation errors fail
    immediately before touching the network.
    """

    def __init__(self, config: MilvusStoreConfig | None = None, client: Any | None = None) -> None:
        self._config = config or MilvusStoreConfig()
        if client is None:
            from pymilvus import MilvusClient

            client = MilvusClient(
                uri=self._config.uri,
                token=self._config.token or None,
            )
        self._client = client
        self._collection = self._config.collection_name
        self._collection_ready = False

    @property
    def config(self) -> MilvusStoreConfig:
        return self._config

    @property
    def collection_name(self) -> str:
        return self._collection

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()

    def _call(self, operation: str, func: Callable[..., T], **kwargs: Any) -> T:
        attempt = 0
        while True:
            try:
                return func(**kwargs)
            except (DataValidationError, ValueError, TypeError):
                raise
            except Exception as exc:  # pragma: no cover - exercised with fake failures
                if attempt >= self._config.max_retries:
                    raise StoreError(
                        f"Milvus {operation} failed after {attempt + 1} attempt(s): {exc}"
                    ) from exc
                delay = self._config.retry_backoff_seconds * (2 ** attempt)
                logger.warning(
                    "Milvus %s failed (attempt %d/%d): %s; retrying in %.2fs",
                    operation,
                    attempt + 1,
                    self._config.max_retries + 1,
                    exc,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                attempt += 1

    def _build_schema(self) -> Any:
        from pymilvus import DataType

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=160)
        schema.add_field(field_name="clip_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="frame_ts", datatype=DataType.INT64)
        schema.add_field(field_name="image_uri", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="caption", datatype=DataType.VARCHAR, max_length=2048)
        schema.add_field(field_name="weather", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="road_type", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="time_of_day", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="city", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="speed_kmh", datatype=DataType.DOUBLE)
        schema.add_field(field_name="risk_score", datatype=DataType.DOUBLE)
        schema.add_field(field_name="tags", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="image_vector", datatype=DataType.FLOAT_VECTOR, dim=self._config.dim)
        schema.add_field(field_name="text_vector", datatype=DataType.FLOAT_VECTOR, dim=self._config.dim)
        return schema

    def ensure_collection(self) -> None:
        """Create the collection with HNSW indexes if missing, then load it."""

        if self._collection_ready:
            return
        exists = self._call(
            "has_collection",
            self._client.has_collection,
            collection_name=self._collection,
        )
        if not exists:
            schema = self._build_schema()
            index_params = self._client.prepare_index_params()
            for field_name in VECTOR_FIELDS:
                index_params.add_index(
                    field_name=field_name,
                    index_type="HNSW",
                    metric_type=self._config.metric_type,
                    params={
                        "M": self._config.hnsw_m,
                        "efConstruction": self._config.ef_construction,
                    },
                )
            self._call(
                "create_collection",
                self._client.create_collection,
                collection_name=self._collection,
                schema=schema,
                index_params=index_params,
                consistency_level=self._config.consistency_level,
            )
        self._call(
            "load_collection",
            self._client.load_collection,
            collection_name=self._collection,
        )
        self._collection_ready = True

    def upsert(self, items: Sequence[EmbeddedScenario]) -> int:
        if not items:
            return 0
        rows: list[dict[str, object]] = []
        for item in items:
            image_vector = validate_vector(
                item.image_vector,
                dim=self._config.dim,
                field_name="image_vector",
            )
            text_vector = validate_vector(
                item.text_vector,
                dim=self._config.dim,
                field_name="text_vector",
            )
            rows.append(item.record.to_row(image_vector, text_vector))
        self.ensure_collection()
        self._call(
            "upsert",
            self._client.upsert,
            collection_name=self._collection,
            data=rows,
        )
        return len(rows)

    def search(
        self,
        vector: Sequence[float],
        top_k: int = 5,
        filters: ScenarioFilter | None = None,
        mode: str = "hybrid",
    ) -> list[SearchHit]:
        validate_mode(mode)
        validate_top_k(top_k)
        query_vector = list(
            validate_vector(
                vector,
                dim=self._config.dim,
                field_name="query vector",
            )
        )
        expr = filters.to_expr() if filters is not None else ""
        output_fields = list(RECORD_OUTPUT_FIELDS)
        ef = max(64, top_k * 8)
        search_params = {"metric_type": self._config.metric_type, "params": {"ef": ef}}

        if mode == "hybrid":
            from pymilvus import AnnSearchRequest, RRFRanker

            requests = [
                AnnSearchRequest(
                    data=[query_vector],
                    anns_field=field_name,
                    param=dict(search_params),
                    limit=top_k,
                    expr=expr or None,
                )
                for field_name in ("text_vector", "image_vector")
            ]
            raw = self._call(
                "hybrid_search",
                self._client.hybrid_search,
                collection_name=self._collection,
                reqs=requests,
                ranker=RRFRanker(self._config.rrf_k),
                limit=top_k,
                output_fields=output_fields,
            )
        else:
            anns_field = "text_vector" if mode == "text" else "image_vector"
            raw = self._call(
                "search",
                self._client.search,
                collection_name=self._collection,
                data=[query_vector],
                anns_field=anns_field,
                search_params=search_params,
                limit=top_k,
                filter=expr,
                output_fields=output_fields,
            )
        return self._to_hits(raw)

    @staticmethod
    def _to_hits(raw: Any) -> list[SearchHit]:
        if not raw:
            return []
        rows = raw[0] if isinstance(raw[0], (list, tuple)) else raw
        hits: list[SearchHit] = []
        for row in rows or []:
            entity = dict(row.get("entity") or {})
            if "id" in row and "id" not in entity:
                entity["id"] = row["id"]
            record = ScenarioRecord.from_mapping(entity)
            score = float(row.get("distance", row.get("score", 0.0)))
            hits.append(
                SearchHit(
                    record_id=str(row.get("id", record.record_id)),
                    score=score,
                    record=record,
                )
            )
        return hits

    def delete_clip(self, clip_id: str) -> int:
        result = self._call(
            "delete",
            self._client.delete,
            collection_name=self._collection,
            filter=f'clip_id == "{escape_milvus_string(clip_id)}"',
        )
        if isinstance(result, dict):
            return int(result.get("delete_count", 0))
        return 0

    def scan(self) -> list[ScenarioRecord]:
        records: list[ScenarioRecord] = []
        offset = 0
        while True:
            rows = self._call(
                "query_scan",
                self._client.query,
                collection_name=self._collection,
                filter="",
                output_fields=list(RECORD_OUTPUT_FIELDS),
                offset=offset,
                limit=self._config.page_size,
            )
            for row in rows:
                records.append(ScenarioRecord.from_mapping(row))
            if len(rows) < self._config.page_size:
                break
            offset += len(rows)
        return records

    def count(self) -> int:
        rows = self._call(
            "query_count",
            self._client.query,
            collection_name=self._collection,
            filter="",
            output_fields=["count(*)"],
        )
        if not rows:
            return 0
        row = rows[0]
        for key, value in row.items():
            if "count" in key:
                return int(value)
        return 0