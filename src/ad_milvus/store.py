"""Storage abstraction shared by the Milvus and in-memory backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from .filters import ScenarioFilter
from .models import ScenarioRecord

SEARCH_MODES = ("hybrid", "text", "image")


def validate_mode(mode: str) -> str:
    if mode not in SEARCH_MODES:
        raise ValueError(f"unsupported search mode {mode!r}; expected one of {SEARCH_MODES}")
    return mode


def validate_top_k(top_k: int) -> int:
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    return top_k


@dataclass(frozen=True)
class EmbeddedScenario:
    record: ScenarioRecord
    image_vector: tuple[float, ...]
    text_vector: tuple[float, ...]


@dataclass(frozen=True)
class SearchHit:
    record_id: str
    score: float
    record: ScenarioRecord


class ScenarioStore(Protocol):
    def upsert(self, items: Sequence[EmbeddedScenario]) -> int: ...

    def search(
        self,
        vector: Sequence[float],
        top_k: int = 5,
        filters: ScenarioFilter | None = None,
        mode: str = "hybrid",
    ) -> list[SearchHit]: ...

    def delete_clip(self, clip_id: str) -> int: ...

    def scan(self) -> list[ScenarioRecord]: ...

    def count(self) -> int: ...