"""Indexing and retrieval orchestration plumbing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .embedder import Embedder
from .filters import ScenarioFilter
from .models import ScenarioRecord
from .query import ParsedQuery, parse_query
from .store import EmbeddedScenario, ScenarioStore, SearchHit, validate_mode, validate_top_k


class ScenarioIndexer:
    """Encode scenario frames and write them to a vector store."""

    def __init__(self, store: ScenarioStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    def build_item(self, record: ScenarioRecord) -> EmbeddedScenario:
        return EmbeddedScenario(
            record=record,
            image_vector=tuple(self._embedder.encode_scene(record)),
            text_vector=tuple(self._embedder.encode_text(record.caption)),
        )

    def index(self, records: Iterable[ScenarioRecord]) -> int:
        items = [self.build_item(record) for record in records]
        if not items:
            return 0
        return self._store.upsert(items)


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
        vector = self._embedder.encode_text(parsed.semantic_text)
        hits = self._store.search(
            vector,
            top_k=top_k,
            filters=parsed.filters,
            mode=mode,
        )
        return SearchResult(parsed=parsed, hits=tuple(hits))