from __future__ import annotations

import pytest

from ad_milvus import ScenarioFilter, ScenarioRecord


def _record(**overrides) -> ScenarioRecord:
    data = {
        "clip_id": "clip-1",
        "frame_ts": 1000,
        "image_uri": "s3://bucket/frame.jpg",
        "caption": "雨夜隧道口施工区",
        "weather": "rainy",
        "road_type": "tunnel",
        "time_of_day": "night",
        "city": "合肥",
        "speed_kmh": 38.5,
        "risk_score": 0.94,
        "tags": ("construction", "puddle"),
    }
    data.update(overrides)
    return ScenarioRecord(**data)


def test_empty_filter_renders_empty_expression() -> None:
    scenario_filter = ScenarioFilter()
    assert scenario_filter.is_empty
    assert scenario_filter.to_expr() == ""


def test_to_expr_covers_all_clauses() -> None:
    scenario_filter = ScenarioFilter(
        weather=("rainy",),
        road_type=("tunnel", "urban"),
        time_of_day=("night",),
        cities=("合肥",),
        max_speed_kmh=40,
        min_risk_score=0.5,
        required_tags=("construction", "puddle"),
    )
    expr = scenario_filter.to_expr()
    assert expr == (
        'weather == "rainy" and '
        'road_type in ["tunnel", "urban"] and '
        'time_of_day == "night" and '
        'city == "合肥" and '
        "speed_kmh <= 40.0 and "
        "risk_score >= 0.5 and "
        'tags like "%|construction|%" and '
        'tags like "%|puddle|%"'
    )
    assert not scenario_filter.is_empty


def test_string_escaping_in_expression() -> None:
    expr = ScenarioFilter(cities=('合"肥\\市',)).to_expr()
    assert expr == 'city == "合\\"肥\\\\市"'


def test_filter_validation() -> None:
    with pytest.raises(ValueError):
        ScenarioFilter(weather=("Rainy",))
    with pytest.raises(ValueError):
        ScenarioFilter(required_tags=("Bad Tag",))
    with pytest.raises(ValueError):
        ScenarioFilter(cities=(" ",))
    with pytest.raises(ValueError):
        ScenarioFilter(max_speed_kmh=-1)
    with pytest.raises(ValueError):
        ScenarioFilter(min_risk_score=1.2)


def test_matches_record() -> None:
    scenario_filter = ScenarioFilter(
        weather=("rainy",),
        road_type=("tunnel",),
        time_of_day=("night",),
        cities=("合肥",),
        max_speed_kmh=40,
        min_risk_score=0.9,
        required_tags=("construction",),
    )
    assert scenario_filter.matches(_record())
    assert not scenario_filter.matches(_record(weather="sunny"))
    assert not scenario_filter.matches(_record(road_type="urban"))
    assert not scenario_filter.matches(_record(speed_kmh=50.0))
    assert not scenario_filter.matches(_record(risk_score=0.5))
    assert not scenario_filter.matches(_record(tags=("puddle",)))


def test_merged_applies_and_semantics() -> None:
    left = ScenarioFilter(
        weather=("rainy", "snowy"),
        cities=("合肥",),
        max_speed_kmh=60,
        min_risk_score=0.3,
        required_tags=("construction",),
    )
    right = ScenarioFilter(
        weather=("rainy",),
        time_of_day=("night",),
        max_speed_kmh=40,
        min_risk_score=0.6,
        required_tags=("puddle",),
    )
    merged = left.merged(right)
    assert merged.weather == ("rainy", "snowy")
    assert merged.cities == ("合肥",)
    assert merged.time_of_day == ("night",)
    assert merged.max_speed_kmh == 40
    assert merged.min_risk_score == 0.6
    assert merged.required_tags == ("construction", "puddle")