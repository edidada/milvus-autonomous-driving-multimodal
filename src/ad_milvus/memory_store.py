"""In-memory vector store used for local demos and unit tests (no Milvus needed)."""

from __future__ import annotations

import math
from typing import Sequence

from .filters import ScenarioFilter
from .models import ScenarioRecord
from .store import EmbeddedScenario, SearchHit, validate_mode, validate_top_k


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"vector dimension mismatch: {len(left)} != {len(right)}")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class InMemoryScenarioStore:
    """Brute-force cosine store with the same contract as the Milvus backend."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[ScenarioRecord, tuple[float, ...], tuple[float, ...]]] = {}

    def upsert(self, items: Sequence[EmbeddedScenario]) -> int:
        dim: int | None = None
        for item in items:
            image_vector = tuple(float(v) for v in item.image_vector)
            text_vector = tuple(float(v) for v in item.text_vector)
            if len(image_vector) != len(text_vector):
                raise ValueError("image and text vectors must share the same dimension")
            if dim is None:
                dim = len(image_vector)
            elif len(image_vector) != dim:
                raise ValueError("all vectors in a batch must share the same dimension")
            self._items[item.record.record_id] = (item.record, image_vector, text_vector)
        return len(items)

    def search(
        self,
        vector: Sequence[float],
        top_k: int = 5,
        filters: ScenarioFilter | None = None,
        mode: str = "hybrid",
    ) -> list[SearchHit]:
        validate_mode(mode)
        validate_top_k(top_k)
        query = tuple(float(v) for v in vector)
        hits: list[SearchHit] = []
        for record_id, (record, image_vector, text_vector) in self._items.items():
            if filters is not None and not filters.matches(record):
                continue
            if mode == "text":
                score = cosine_similarity(query, text_vector)
            elif mode == "image":
                score = cosine_similarity(query, image_vector)
            else:
                score = 0.5 * (
                    cosine_similarity(query, text_vector) + cosine_similarity(query, image_vector)
                )
            hits.append(SearchHit(record_id=record_id, score=float(score), record=record))
        hits.sort(key=lambda hit: (-hit.score, hit.record_id))
        return hits[:top_k]

    def delete_clip(self, clip_id: str) -> int:
        removed = [
            record_id
            for record_id, (record, _, _) in self._items.items()
            if record.clip_id == clip_id
        ]
        for record_id in removed:
            del self._items[record_id]
        return len(removed)

    def scan(self) -> list[ScenarioRecord]:
        return [self._items[record_id][0] for record_id in sorted(self._items)]

    def count(self) -> int:
        return len(self._items)