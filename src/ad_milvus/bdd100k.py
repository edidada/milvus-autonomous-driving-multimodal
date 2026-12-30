"""BDD100K label adapter: convert official label JSON into ScenarioRecord JSONL.

The adapter only needs ``bdd100k_labels_release.zip`` (the official label release
from the BDD100K download page).  Image bytes are not read here because the
offline ``HashingEmbedder`` encodes scene metadata and captions; the emitted
``image_uri`` follows the official ``bdd100k/images/10k/<split>/<name>`` layout
so real image encoders (CLIP etc.) can be plugged in later without re-importing.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from .models import ScenarioRecord

WEATHER_MAP: dict[str, str] = {
    "clear": "sunny",
    "rainy": "rainy",
    "snowy": "snowy",
    "foggy": "foggy",
    "overcast": "overcast",
    "partly cloudy": "partly_cloudy",
    "undefined": "unknown",
}

SCENE_MAP: dict[str, str] = {
    "city street": "urban",
    "highway": "highway",
    "residential": "residential",
    "parking lot": "parking",
    "gas stations": "gas_station",
    "tunnel": "tunnel",
    "undefined": "unknown",
}

TIME_MAP: dict[str, str] = {
    "daytime": "day",
    "night": "night",
    "dawn/dusk": "dusk",
    "undefined": "unknown",
}

CATEGORY_TO_TAG: dict[str, str] = {
    # legacy label release names
    "person": "pedestrian",
    "rider": "cyclist",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "train": "train",
    "motor": "motorcycle",
    "bike": "bicycle",
    "traffic light": "traffic_light",
    "traffic sign": "traffic_sign",
    # Detection 2020 (det_20) class names
    "pedestrian": "pedestrian",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
}

TAG_ZH: dict[str, str] = {
    "pedestrian": "行人",
    "cyclist": "骑行者",
    "car": "小汽车",
    "truck": "大货车",
    "bus": "公交车",
    "train": "火车",
    "motorcycle": "摩托车",
    "bicycle": "自行车",
    "traffic_light": "交通灯",
    "traffic_sign": "交通标志",
    "other_vehicle": "其他车辆",
}

WEATHER_ZH: dict[str, str] = {
    "sunny": "晴天",
    "rainy": "雨天",
    "snowy": "雪天",
    "foggy": "雾天",
    "overcast": "阴天",
    "partly_cloudy": "多云",
    "unknown": "",
}

SCENE_ZH: dict[str, str] = {
    "urban": "城市道路",
    "highway": "高速公路",
    "residential": "居民区道路",
    "parking": "停车场",
    "gas_station": "加油站",
    "tunnel": "隧道",
    "unknown": "",
}

TIME_ZH: dict[str, str] = {
    "day": "白天",
    "night": "夜晚",
    "dusk": "傍晚",
    "dawn": "清晨",
    "unknown": "",
}

VULNERABLE_TAGS = frozenset({"pedestrian", "cyclist", "bicycle", "motorcycle"})
ADVERSE_WEATHER = frozenset({"rainy", "snowy", "foggy"})
LARGE_VEHICLE_TAGS = frozenset({"truck", "bus"})
RISK_LIGHT_TAGS = frozenset({"red_light", "yellow_light"})


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "unknown"


def _normalize_enum(raw: Any, mapping: Mapping[str, str]) -> str:
    key = str(raw or "").strip().lower()
    if key in mapping:
        return mapping[key]
    if not key:
        return "unknown"
    return _slug(key)


def _category_tag(category: str) -> str | None:
    key = category.strip().lower()
    if not key:
        return None
    if key in CATEGORY_TO_TAG:
        return CATEGORY_TO_TAG[key]
    slug = _slug(key)
    if slug == "unknown":
        return None
    if not slug[0].isalpha():
        slug = f"obj_{slug}"
    return slug


def estimate_risk(
    weather: str,
    road_type: str,
    time_of_day: str,
    tags: Iterable[str],
) -> float:
    """Deterministic heuristic risk score in [0, 1] used for corner-case ranking.

    This is NOT a ground-truth risk label; it prioritises frames containing
    vulnerable road users, adverse weather, night driving, large vehicles,
    red/yellow lights and tunnel/highway context for the mining stage.
    """

    tag_set = set(tags)
    score = 0.15
    if tag_set & VULNERABLE_TAGS:
        score += 0.25
    if weather in ADVERSE_WEATHER:
        score += 0.15
    if time_of_day == "night":
        score += 0.15
    if tag_set & LARGE_VEHICLE_TAGS:
        score += 0.10
    if tag_set & RISK_LIGHT_TAGS:
        score += 0.10
    if road_type in {"tunnel", "highway"}:
        score += 0.05
    return round(min(score, 1.0), 2)


def _build_caption(
    weather: str,
    road_type: str,
    time_of_day: str,
    counts: Counter[str],
) -> str:
    prefix = "".join(
        [
            WEATHER_ZH.get(weather, ""),
            SCENE_ZH.get(road_type, ""),
            TIME_ZH.get(time_of_day, ""),
        ]
    )
    if not prefix:
        prefix = "未知场景"
    parts: list[str] = []
    for tag, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        label = TAG_ZH.get(tag)
        if not label:
            continue
        parts.append(f"{label}×{count}" if count > 1 else label)
    if parts:
        return f"{prefix}，画面中有" + "、".join(parts)
    return f"{prefix}，画面中未标注目标"


def entry_to_record(
    entry: Mapping[str, Any],
    image_dir: str = "bdd100k/images/10k/val",
) -> ScenarioRecord:
    """Map one BDD100K label entry to the canonical ScenarioRecord model."""

    name = str(entry.get("name", "")).strip()
    if not name:
        raise ValueError("BDD100K entry is missing 'name'")

    attributes = entry.get("attributes") or {}
    if not isinstance(attributes, Mapping):
        attributes = {}

    weather = _normalize_enum(attributes.get("weather"), WEATHER_MAP)
    road_type = _normalize_enum(attributes.get("scene"), SCENE_MAP)
    time_of_day = _normalize_enum(attributes.get("timeofday"), TIME_MAP)

    raw_labels = entry.get("labels") or []
    if not isinstance(raw_labels, list):
        raw_labels = []

    counts: Counter[str] = Counter()
    tag_values: list[str] = []
    for label in raw_labels:
        if not isinstance(label, Mapping):
            continue
        category = str(label.get("category", ""))
        tag = _category_tag(category)
        if tag is None:
            continue
        counts[tag] += 1
        tag_values.append(tag)
        if tag == "traffic_light":
            label_attributes = label.get("attributes") or {}
            if isinstance(label_attributes, Mapping):
                color = str(label_attributes.get("trafficLightColor", "")).strip().lower()
                if color in {"red", "yellow"}:
                    tag_values.append(f"{color}_light")

    tags = tuple(sorted(set(tag_values)))
    caption = _build_caption(weather, road_type, time_of_day, counts)
    risk_score = estimate_risk(weather, road_type, time_of_day, tags)

    raw_timestamp = entry.get("timestamp", 0)
    try:
        frame_ts = max(int(raw_timestamp), 0) if raw_timestamp not in (None, "") else 0
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid timestamp for {name!r}: {raw_timestamp!r}") from exc

    return ScenarioRecord(
        clip_id=Path(name).stem,
        frame_ts=frame_ts,
        image_uri=f"{image_dir.rstrip('/')}/{name.lstrip('/')}",
        caption=caption,
        weather=weather,
        road_type=road_type,
        time_of_day=time_of_day,
        city="unknown",
        speed_kmh=0.0,
        risk_score=risk_score,
        tags=tags,
    )


def load_bdd100k_labels(path: str | Path) -> list[Mapping[str, Any]]:
    labels_path = Path(path)
    with labels_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"{labels_path}: expected a JSON array of label entries")
    return payload


def convert_bdd100k(
    labels_path: str | Path,
    output_path: str | Path,
    *,
    image_dir: str = "bdd100k/images/10k/val",
    limit: int | None = None,
) -> int:
    """Convert a BDD100K labels JSON file into a ScenarioRecord JSONL manifest."""

    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer")
    entries = load_bdd100k_labels(labels_path)
    if limit is not None:
        entries = entries[:limit]

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as handle:
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, Mapping):
                raise ValueError(f"{labels_path}: entry {index} must be a JSON object")
            try:
                record = entry_to_record(entry, image_dir=image_dir)
            except ValueError as exc:
                raise ValueError(f"{labels_path}: entry {index}: {exc}") from exc
            handle.write(json.dumps(record.to_manifest_dict(), ensure_ascii=False) + "\n")
            written += 1
    return written