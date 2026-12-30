"""Storage abstraction shared by the Milvus and in-memory backends."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from .errors import DataValidationError
from .filters import ScenarioFilter
from .models import ScenarioRecord

SEARCH_MODES = ("hybrid", "text", "image")


def validate_mode(mode: str) -> str:
    if mode not in SEARCH_MODES:
        raise DataValidationError(
            f"unsupported search mode {mode!r}; expected one of {SEARCH_MODES}"
        )
    return mode


def validate_top_k(top_k: int) -> int:
    if not isinstance(top_k, int) or top_k <= 0:
        raise DataValidationError("top_k must be a positive integer")
    return top_k


def validate_vector(
    vector: Sequence[float],
    *,
    dim: int | None = None,
    field_name: str = "vector",
) -> tuple[float, ...]:
    """Normalize to a finite float tuple and optionally enforce a dimension."""

    values = tuple(float(value) for value in vector)
    if not values:
        raise DataValidationError(f"{field_name} must not be empty")
    if dim is not None and len(values) != dim:
        raise DataValidationError(
            f"{field_name} dimension mismatch: {len(values)} != {dim}"
        )
    if not all(math.isfinite(value) for value in values):
        raise DataValidationError(f"{field_name} must contain finite values")
    return values


@dataclass(frozen=True)
class EmbeddedScenario:
    record: ScenarioRecord
    image_vector: tuple[float, ...]
    text_vector: tuple[float, ...]

    def __post_init__(self) -> None:
        image_vector = validate_vector(self.image_vector, field_name="image_vector")
        text_vector = validate_vector(self.text_vector, field_name="text_vector")
        if len(image_vector) != len(text_vector):
            raise DataValidationError(
                "image and text vectors must share the same dimension"
            )
        object.__setattr__(self, "image_vector", image_vector)
        object.__setattr__(self, "text_vector", text_vector)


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