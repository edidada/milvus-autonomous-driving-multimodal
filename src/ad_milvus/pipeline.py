"""Indexing and retrieval orchestration plumbing."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

from .embedder import Embedder, encode_scenes_batch
from .errors import DataValidationError, EmbeddingError
from .filters import ScenarioFilter
from .models import ScenarioRecord
from .query import ParsedQuery, parse_query
from .store import (
    EmbeddedScenario,
    ScenarioStore,
    SearchHit,
    validate_mode,
    validate_top_k,
)

logger = logging.getLogger(__name__)

DEFAULT_INDEX_BATCH_SIZE = 16


class ScenarioIndexer:
    """Stream-encode scenario frames and write them to a vector store in batches.

    Records are consumed lazily and only one batch of vectors is materialized at
    a time, so multi-million-frame manifests do not require proportional memory.
    Embedders that implement ``encode_scenes`` / ``encode_texts`` are invoked in
    batches to amortize GPU/model overhead.
    """

    def __init__(
        self,
        store: ScenarioStore,
        embedder: Embedder,
        batch_size: int = DEFAULT_INDEX_BATCH_SIZE,
    ) -> None:
        if batch_size <= 0:
            raise DataValidationError("batch_size must be a positive integer")
        self._store = store
        self._embedder = embedder
        self._batch_size = int(batch_size)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def build_item(self, record: ScenarioRecord) -> EmbeddedScenario:
        return EmbeddedScenario(
            record=record,
            image_vector=tuple(self._embedder.encode_scene(record)),
            text_vector=tuple(self._embedder.encode_text(record.caption)),
        )

    def _encode_texts(self, records: Sequence[ScenarioRecord]) -> list[list[float]]:
        captions = [record.caption for record in records]
        batch_encoder = getattr(self._embedder, "encode_texts", None)
        if callable(batch_encoder):
            vectors = batch_encoder(captions)
        else:
            vectors = [self._embedder.encode_text(caption) for caption in captions]
        if len(vectors) != len(records):
            raise EmbeddingError(
                f"embedder returned {len(vectors)} text vectors for {len(records)} records"
            )
        return vectors

    def _build_batch(self, records: Sequence[ScenarioRecord]) -> list[EmbeddedScenario]:
        image_vectors = encode_scenes_batch(self._embedder, records)
        text_vectors = self._encode_texts(records)
        return [
            EmbeddedScenario(
                record=record,
                image_vector=tuple(image_vector),
                text_vector=tuple(text_vector),
            )
            for record, image_vector, text_vector in zip(
                records, image_vectors, text_vectors, strict=True
            )
        ]

    def _flush(self, batch: list[ScenarioRecord]) -> int:
        if not batch:
            return 0
        items = self._build_batch(batch)
        written = self._store.upsert(items)
        logger.info("indexed batch records=%d written=%d", len(batch), written)
        return written

    def index(self, records: Iterable[ScenarioRecord], *, batch_size: int | None = None) -> int:
        effective_batch_size = self._batch_size if batch_size is None else int(batch_size)
        if effective_batch_size <= 0:
            raise DataValidationError("batch_size must be a positive integer")
        total = 0
        batch: list[ScenarioRecord] = []
        for record in records:
            batch.append(record)
            if len(batch) >= effective_batch_size:
                total += self._flush(batch)
                batch = []
        total += self._flush(batch)
        return total


@dataclass(frozen=True)
class SearchResult:
    parsed: ParsedQuery
    hits: tuple[SearchHit, ...]


class ScenarioRetriever:
    """Natural-language scenario retrieval over structured + vector signals."""

    def __init__(self, store: ScenarioStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: ScenarioFilter | None = None,
        mode: str = "hybrid",
    ) -> SearchResult:
        validate_mode(mode)
        validate_top_k(top_k)
        parsed = parse_query(query, base_filter=filters)
        started = time.perf_counter()
        vector = self._embedder.encode_text(parsed.semantic_text)
        hits = self._store.search(
            vector,
            top_k=top_k,
            filters=parsed.filters,
            mode=mode,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "search mode=%s top_k=%d hits=%d elapsed_ms=%.1f",
            mode,
            top_k,
            len(hits),
            elapsed_ms,
        )
        return SearchResult(parsed=parsed, hits=tuple(hits))