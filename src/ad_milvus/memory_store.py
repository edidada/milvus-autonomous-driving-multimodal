"""In-memory vector store used for local demos and unit tests (no Milvus needed)."""

from __future__ import annotations

import math
import threading
from typing import Sequence

from .errors import DataValidationError
from .filters import ScenarioFilter
from .models import ScenarioRecord
from .store import (
    EmbeddedScenario,
    SearchHit,
    validate_mode,
    validate_top_k,
    validate_vector,
)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise DataValidationError(
            f"vector dimension mismatch: {len(left)} != {len(right)}"
        )
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class InMemoryScenarioStore:
    """Thread-safe brute-force cosine store matching the Milvus backend contract."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[ScenarioRecord, tuple[float, ...], tuple[float, ...]]] = {}
        self._dim: int | None = None
        self._lock = threading.RLock()

    def upsert(self, items: Sequence[EmbeddedScenario]) -> int:
        if not items:
            return 0
        # Validate the full batch before mutating so a bad item cannot leave a
        # partially updated in-memory store.
        normalized: list[
            tuple[str, ScenarioRecord, tuple[float, ...], tuple[float, ...]]
        ] = []
        dim = self._dim
        for item in items:
            image_vector = validate_vector(item.image_vector, field_name="image_vector")
            text_vector = validate_vector(item.text_vector, field_name="text_vector")
            if len(image_vector) != len(text_vector):
                raise DataValidationError(
                    "image and text vectors must share the same dimension"
                )
            if dim is None:
                dim = len(image_vector)
            elif len(image_vector) != dim:
                raise DataValidationError(
                    f"all vectors must share the same dimension: "
                    f"{len(image_vector)} != {dim}"
                )
            normalized.append(
                (item.record.record_id, item.record, image_vector, text_vector)
            )
        with self._lock:
            self._dim = dim
            for record_id, record, image_vector, text_vector in normalized:
                self._items[record_id] = (record, image_vector, text_vector)
        return len(normalized)

    def search(
        self,
        vector: Sequence[float],
        top_k: int = 5,
        filters: ScenarioFilter | None = None,
        mode: str = "hybrid",
    ) -> list[SearchHit]:
        validate_mode(mode)
        validate_top_k(top_k)
        with self._lock:
            query = validate_vector(vector, dim=self._dim, field_name="query vector")
            snapshot = list(self._items.items())
        hits: list[SearchHit] = []
        for record_id, (record, image_vector, text_vector) in snapshot:
            if filters is not None and not filters.matches(record):
                continue
            if mode == "text":
                score = cosine_similarity(query, text_vector)
            elif mode == "image":
                score = cosine_similarity(query, image_vector)
            else:
                score = 0.5 * (
                    cosine_similarity(query, text_vector)
                    + cosine_similarity(query, image_vector)
                )
            hits.append(SearchHit(record_id=record_id, score=float(score), record=record))
        hits.sort(key=lambda hit: (-hit.score, hit.record_id))
        return hits[:top_k]

    def delete_clip(self, clip_id: str) -> int:
        with self._lock:
            removed = [
                record_id
                for record_id, (record, _, _) in self._items.items()
                if record.clip_id == clip_id
            ]
            for record_id in removed:
                del self._items[record_id]
            if not self._items:
                self._dim = None
            return len(removed)

    def scan(self) -> list[ScenarioRecord]:
        with self._lock:
            return [self._items[record_id][0] for record_id in sorted(self._items)]

    def count(self) -> int:
        with self._lock:
            return len(self._items)