from __future__ import annotations

import pytest

from ad_milvus import ScenarioFilter, parse_query


def test_parse_rainy_tunnel_construction_query() -> None:
    parsed = parse_query("雨夜隧道口的施工区")
    assert parsed.filters.weather == ("rainy",)
    assert parsed.filters.time_of_day == ("night",)
    assert parsed.filters.road_type == ("tunnel",)
    assert parsed.filters.required_tags == ("construction",)
    assert "雨夜" in parsed.matched_keywords
    assert "隧道" in parsed.matched_keywords
    assert "施工区" in parsed.matched_keywords
    assert parsed.filters.to_expr() == (
        'weather == "rainy" and '
        'road_type == "tunnel" and '
        'time_of_day == "night" and '
        'tags like "%|construction|%"'
    )


def test_parse_multiple_attributes() -> None:
    parsed = parse_query("雪天高速公路大货车加塞")
    assert parsed.filters.weather == ("snowy",)
    assert parsed.filters.road_type == ("highway",)
    assert parsed.filters.required_tags == ("cut_in", "truck")


def test_base_filter_is_merged() -> None:
    base = ScenarioFilter(cities=("合肥",), max_speed_kmh=50)
    parsed = parse_query("雨夜隧道施工", base_filter=base)
    assert parsed.filters.cities == ("合肥",)
    assert parsed.filters.max_speed_kmh == 50
    assert parsed.filters.weather == ("rainy",)
    assert parsed.filters.road_type == ("tunnel",)
    assert parsed.filters.required_tags == ("construction",)


def test_query_without_keywords_has_empty_filter() -> None:
    parsed = parse_query("帮我找一些有挑战的片段")
    assert parsed.filters.is_empty
    assert parsed.matched_keywords == ()


def test_empty_query_rejected() -> None:
    with pytest.raises(ValueError):
        parse_query("   ")