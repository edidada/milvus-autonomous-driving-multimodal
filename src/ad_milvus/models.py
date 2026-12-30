"""Domain model for driving scenario frames stored in Milvus."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from .errors import DataValidationError

TAG_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
ATTR_PATTERN = re.compile(r"^[a-z0-9_]+$")
TAG_DELIMITER = "|"
MAX_CLIP_ID_LENGTH = 128
MAX_IMAGE_URI_LENGTH = 512
MAX_CAPTION_LENGTH = 2048
MAX_CITY_LENGTH = 64


def normalize_tags(tags: Iterable[str]) -> tuple[str, ...]:
    """Lowercase, validate and de-duplicate scenario tags while keeping order."""

    result: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        tag = str(raw).strip().lower()
        if not tag:
            continue
        if not TAG_PATTERN.match(tag):
            raise DataValidationError(
                f"invalid tag {raw!r}: expected lowercase snake_case"
            )
        if tag not in seen:
            seen.add(tag)
            result.append(tag)
    return tuple(result)


def tag_string(tags: Iterable[str]) -> str:
    """Serialize tags as ``|a|b|`` so Milvus LIKE can match whole tags reliably."""

    items = tuple(tags)
    if not items:
        return ""
    return TAG_DELIMITER + TAG_DELIMITER.join(items) + TAG_DELIMITER


def parse_tag_string(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return normalize_tags(part for part in value.split(TAG_DELIMITER) if part)


@dataclass(frozen=True)
class ScenarioRecord:
    """One keyframe of a driving clip enriched with structured metadata."""

    clip_id: str
    frame_ts: int
    image_uri: str
    caption: str
    weather: str = "unknown"
    road_type: str = "unknown"
    time_of_day: str = "unknown"
    city: str = "unknown"
    speed_kmh: float = 0.0
    risk_score: float = 0.0
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.clip_id, str) or not self.clip_id.strip():
            raise DataValidationError("clip_id must be a non-empty string")
        if len(self.clip_id) > MAX_CLIP_ID_LENGTH:
            raise DataValidationError(
                f"clip_id length must be <= {MAX_CLIP_ID_LENGTH}"
            )
        if self.frame_ts < 0:
            raise DataValidationError("frame_ts must be >= 0")
        if self.speed_kmh < 0:
            raise DataValidationError("speed_kmh must be >= 0")
        if not 0.0 <= self.risk_score <= 1.0:
            raise DataValidationError("risk_score must be within [0, 1]")
        if len(self.image_uri) > MAX_IMAGE_URI_LENGTH:
            raise DataValidationError(
                f"image_uri length must be <= {MAX_IMAGE_URI_LENGTH}"
            )
        if len(self.caption) > MAX_CAPTION_LENGTH:
            raise DataValidationError(
                f"caption length must be <= {MAX_CAPTION_LENGTH}"
            )
        if not isinstance(self.city, str) or not self.city.strip():
            raise DataValidationError("city must be a non-empty string")
        if len(self.city) > MAX_CITY_LENGTH:
            raise DataValidationError(f"city length must be <= {MAX_CITY_LENGTH}")
        for name in ("weather", "road_type", "time_of_day"):
            value = getattr(self, name)
            if not ATTR_PATTERN.match(value):
                raise DataValidationError(
                    f"invalid {name} {value!r}: expected lowercase identifier"
                )
        object.__setattr__(self, "tags", normalize_tags(self.tags))

    @property
    def record_id(self) -> str:
        """Primary key: a clip can contain many frames."""

        return f"{self.clip_id}#{self.frame_ts}"

    @property
    def serialized_tags(self) -> str:
        return tag_string(self.tags)

    def to_manifest_dict(self) -> dict[str, object]:
        """Serialize to the canonical JSONL manifest shape."""

        return {
            "clip_id": self.clip_id,
            "frame_ts": int(self.frame_ts),
            "image_uri": self.image_uri,
            "caption": self.caption,
            "weather": self.weather,
            "road_type": self.road_type,
            "time_of_day": self.time_of_day,
            "city": self.city,
            "speed_kmh": float(self.speed_kmh),
            "risk_score": float(self.risk_score),
            "tags": list(self.tags),
        }

    def to_row(self, image_vector: Iterable[float], text_vector: Iterable[float]) -> dict[str, object]:
        """Convert to the dict shape accepted by MilvusClient.upsert."""

        return {
            "id": self.record_id,
            "clip_id": self.clip_id,
            "frame_ts": int(self.frame_ts),
            "image_uri": self.image_uri,
            "caption": self.caption,
            "weather": self.weather,
            "road_type": self.road_type,
            "time_of_day": self.time_of_day,
            "city": self.city,
            "speed_kmh": float(self.speed_kmh),
            "risk_score": float(self.risk_score),
            "tags": self.serialized_tags,
            "image_vector": [float(v) for v in image_vector],
            "text_vector": [float(v) for v in text_vector],
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "ScenarioRecord":
        """Build a record from a JSONL manifest entry or a Milvus query row."""

        if "clip_id" not in data:
            raise DataValidationError("missing required field: clip_id")
        if "frame_ts" not in data:
            raise DataValidationError("missing required field: frame_ts")
        raw_tags = data.get("tags", ())
        if isinstance(raw_tags, str):
            tags = parse_tag_string(raw_tags)
        elif isinstance(raw_tags, (list, tuple)):
            tags = normalize_tags(str(tag) for tag in raw_tags)
        else:
            raise DataValidationError("tags must be a list or a serialized string")
        try:
            frame_ts = int(data["frame_ts"])  # type: ignore[arg-type]
            speed_kmh = float(data.get("speed_kmh", 0.0))  # type: ignore[arg-type]
            risk_score = float(data.get("risk_score", 0.0))  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"invalid numeric field: {exc}") from exc
        return cls(
            clip_id=str(data["clip_id"]),
            frame_ts=frame_ts,
            image_uri=str(data.get("image_uri", "")),
            caption=str(data.get("caption", "")),
            weather=str(data.get("weather", "unknown")),
            road_type=str(data.get("road_type", "unknown")),
            time_of_day=str(data.get("time_of_day", "unknown")),
            city=str(data.get("city", "unknown")),
            speed_kmh=speed_kmh,
            risk_score=risk_score,
            tags=tags,
        )

    @classmethod
    def iter_jsonl(cls, path: str | Path) -> Iterator["ScenarioRecord"]:
        """Stream records from a JSONL manifest, one validated record at a time."""

        manifest_path = Path(path)
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    payload = json.loads(line)
                    if not isinstance(payload, Mapping):
                        raise DataValidationError("each JSONL line must be an object")
                    yield cls.from_mapping(payload)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise DataValidationError(
                        f"{manifest_path}:{line_number}: {exc}"
                    ) from exc

    @classmethod
    def from_jsonl(cls, path: str | Path) -> list["ScenarioRecord"]:
        return list(cls.iter_jsonl(path))