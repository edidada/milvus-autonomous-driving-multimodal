"""Query understanding: turn a natural-language scenario query into filters."""

from __future__ import annotations

from dataclasses import dataclass

from .filters import ScenarioFilter

WEATHER_TERMS: dict[str, tuple[str, ...]] = {
    "rainy": ("雨夜", "雨天", "下雨", "降雨", "雨"),
    "snowy": ("雪天", "下雪", "积雪", "雪"),
    "foggy": ("大雾", "雾天", "起雾", "雾"),
    "sunny": ("晴天", "晴朗", "阳光", "晴"),
    "overcast": ("阴天", "多云"),
}

TIME_TERMS: dict[str, tuple[str, ...]] = {
    "night": ("夜晚", "夜间", "晚上", "凌晨", "雨夜", "夜"),
    "day": ("白天", "日间", "正午"),
    "dusk": ("傍晚", "黄昏", "日落"),
    "dawn": ("清晨", "黎明", "日出"),
}

ROAD_TERMS: dict[str, tuple[str, ...]] = {
    "tunnel": ("隧道",),
    "highway": ("高速", "高速公路"),
    "intersection": ("十字路口", "路口"),
    "ramp": ("匝道",),
    "parking": ("停车场", "地库", "地下车库"),
    "urban": ("城市道路", "城区", "市区"),
    "mountain": ("山路", "盘山路"),
}

TAG_TERMS: dict[str, tuple[str, ...]] = {
    "construction": ("施工区", "施工", "锥桶", "养护作业"),
    "pedestrian": ("行人", "横穿"),
    "cut_in": ("加塞", "恶意别车", "急变道"),
    "hard_brake": ("急刹", "紧急制动"),
    "puddle": ("积水", "涉水"),
    "backlight": ("逆光", "强光"),
    "truck": ("大货车", "卡车", "货车"),
    "child": ("儿童", "小孩"),
    "obstacle": ("障碍物", "抛洒物", "落石"),
    "cyclist": ("电动车", "自行车", "骑行者"),
}


@dataclass(frozen=True)
class ParsedQuery:
    raw_text: str
    semantic_text: str
    filters: ScenarioFilter
    matched_keywords: tuple[str, ...]


def _match_groups(text: str, groups: dict[str, tuple[str, ...]]) -> tuple[tuple[str, ...], list[str]]:
    values: list[str] = []
    keywords: list[str] = []
    for value, terms in groups.items():
        hits = [term for term in terms if term in text]
        if hits:
            values.append(value)
            for term in hits:
                if term not in keywords:
                    keywords.append(term)
    return tuple(values), keywords


def parse_query(text: str, base_filter: ScenarioFilter | None = None) -> ParsedQuery:
    """Extract structured scenario constraints from free-form Chinese queries.

    Example: ``"雨夜隧道口的施工区"`` becomes weather=rainy, time_of_day=night,
    road_type=tunnel and required tag=construction.
    """

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("query must not be empty")

    weather, weather_keywords = _match_groups(cleaned, WEATHER_TERMS)
    time_of_day, time_keywords = _match_groups(cleaned, TIME_TERMS)
    road_type, road_keywords = _match_groups(cleaned, ROAD_TERMS)
    tags, tag_keywords = _match_groups(cleaned, TAG_TERMS)

    parsed_filter = ScenarioFilter(
        weather=weather,
        road_type=road_type,
        time_of_day=time_of_day,
        required_tags=tags,
    )
    if base_filter is not None:
        parsed_filter = base_filter.merged(parsed_filter)

    matched_keywords = tuple(dict.fromkeys([*weather_keywords, *time_keywords, *road_keywords, *tag_keywords]))
    return ParsedQuery(
        raw_text=text,
        semantic_text=cleaned,
        filters=parsed_filter,
        matched_keywords=matched_keywords,
    )