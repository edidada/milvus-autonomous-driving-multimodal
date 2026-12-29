"""Structured metadata filters translated to Milvus boolean expressions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .models import normalize_tags

if TYPE_CHECKING:
    from .models import ScenarioRecord

ATTR_VALUE_PATTERN = re.compile(r"^[a-z0-9_]+$")


def escape_milvus_string(value: str) -> str:
    """Escape a string literal for a Milvus expression."""

    return value.replace("\\", "\\\\").replace('"', '\\"')


def _validate_enum(field_name: str, values: tuple[str, ...]) -> None:
    for value in values:
        if not ATTR_VALUE_PATTERN.match(value):
            raise ValueError(f"invalid {field_name} filter value {value!r}")


def _in_or_eq(field: str, values: tuple[str, ...]) -> str:
    quoted = [f'"{escape_milvus_string(value)}"' for value in values]
    if len(quoted) == 1:
        return f"{field} == {quoted[0]}"
    return f"{field} in [{', '.join(quoted)}]"


@dataclass(frozen=True)
class ScenarioFilter:
    """Conjunction of structured constraints on scenario metadata.

    Empty tuples mean "no constraint". ``required_tags`` must all be present.
    """

    weather: tuple[str, ...] = ()
    road_type: tuple[str, ...] = ()
    time_of_day: tuple[str, ...] = ()
    cities: tuple[str, ...] = ()
    max_speed_kmh: float | None = None
    min_risk_score: float | None = None
    required_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_enum("weather", self.weather)
        _validate_enum("road_type", self.road_type)
        _validate_enum("time_of_day", self.time_of_day)
        _validate_enum("required_tags", self.required_tags)
        for city in self.cities:
            if not str(city).strip():
                raise ValueError("cities must not contain empty values")
        if self.max_speed_kmh is not None and self.max_speed_kmh < 0:
            raise ValueError("max_speed_kmh must be >= 0")
        if self.min_risk_score is not None and not 0.0 <= self.min_risk_score <= 1.0:
            raise ValueError("min_risk_score must be within [0, 1]")
        object.__setattr__(self, "required_tags", tuple(normalize_tags(self.required_tags)))

    @property
    def is_empty(self) -> bool:
        return not (
            self.weather
            or self.road_type
            or self.time_of_day
            or self.cities
            or self.max_speed_kmh is not None
            or self.min_risk_score is not None
            or self.required_tags
        )

    def merged(self, other: "ScenarioFilter") -> "ScenarioFilter":
        """Combine two filters with AND semantics (unions of enums, stricter bounds)."""

        def union(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(dict.fromkeys((*left, *right)))

        if self.max_speed_kmh is None:
            max_speed = other.max_speed_kmh
        elif other.max_speed_kmh is None:
            max_speed = self.max_speed_kmh
        else:
            max_speed = min(self.max_speed_kmh, other.max_speed_kmh)

        if self.min_risk_score is None:
            min_risk = other.min_risk_score
        elif other.min_risk_score is None:
            min_risk = self.min_risk_score
        else:
            min_risk = max(self.min_risk_score, other.min_risk_score)

        return ScenarioFilter(
            weather=union(self.weather, other.weather),
            road_type=union(self.road_type, other.road_type),
            time_of_day=union(self.time_of_day, other.time_of_day),
            cities=union(self.cities, other.cities),
            max_speed_kmh=max_speed,
            min_risk_score=min_risk,
            required_tags=union(self.required_tags, other.required_tags),
        )

    def to_expr(self) -> str:
        """Render a Milvus boolean expression (empty string when unconstrained)."""

        clauses: list[str] = []
        if self.weather:
            clauses.append(_in_or_eq("weather", self.weather))
        if self.road_type:
            clauses.append(_in_or_eq("road_type", self.road_type))
        if self.time_of_day:
            clauses.append(_in_or_eq("time_of_day", self.time_of_day))
        if self.cities:
            clauses.append(_in_or_eq("city", self.cities))
        if self.max_speed_kmh is not None:
            clauses.append(f"speed_kmh <= {float(self.max_speed_kmh)}")
        if self.min_risk_score is not None:
            clauses.append(f"risk_score >= {float(self.min_risk_score)}")
        for tag in self.required_tags:
            clauses.append(f'tags like "%|{tag}|%"')
        return " and ".join(clauses)

    def matches(self, record: "ScenarioRecord") -> bool:
        """In-process evaluation used by the in-memory store."""

        if self.weather and record.weather not in self.weather:
            return False
        if self.road_type and record.road_type not in self.road_type:
            return False
        if self.time_of_day and record.time_of_day not in self.time_of_day:
            return False
        if self.cities and record.city not in self.cities:
            return False
        if self.max_speed_kmh is not None and record.speed_kmh > self.max_speed_kmh:
            return False
        if self.min_risk_score is not None and record.risk_score < self.min_risk_score:
            return False
        if any(tag not in record.tags for tag in self.required_tags):
            return False
        return True