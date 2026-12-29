from __future__ import annotations

import json
from pathlib import Path

import pytest

from ad_milvus import ScenarioRecord
from ad_milvus.models import parse_tag_string, tag_string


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
        "speed_kmh": 40.0,
        "risk_score": 0.9,
        "tags": ("Construction", "construction", "puddle"),
    }
    data.update(overrides)
    return ScenarioRecord(**data)


def test_record_id_and_tag_normalization() -> None:
    record = _record()
    assert record.record_id == "clip-1#1000"
    assert record.tags == ("construction", "puddle")
    assert record.serialized_tags == "|construction|puddle|"
    assert tag_string(()) == ""
    assert parse_tag_string("|construction|puddle|") == ("construction", "puddle")
    assert parse_tag_string(None) == ()


def test_to_row_contains_milvus_fields() -> None:
    record = _record()
    row = record.to_row([0.1, 0.2], [0.3, 0.4])
    assert row["id"] == "clip-1#1000"
    assert row["frame_ts"] == 1000
    assert row["tags"] == "|construction|puddle|"
    assert row["image_vector"] == [0.1, 0.2]
    assert row["text_vector"] == [0.3, 0.4]


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        _record(clip_id=" ")
    with pytest.raises(ValueError):
        _record(frame_ts=-1)
    with pytest.raises(ValueError):
        _record(risk_score=1.5)
    with pytest.raises(ValueError):
        _record(speed_kmh=-3)
    with pytest.raises(ValueError):
        _record(weather="Rainy Night")
    with pytest.raises(ValueError):
        _record(tags=("Bad Tag",))


def test_from_mapping_and_jsonl(tmp_path: Path) -> None:
    payload = {
        "clip_id": "clip-9",
        "frame_ts": 42,
        "image_uri": "s3://bucket/9.jpg",
        "caption": "雨夜隧道口施工区",
        "weather": "rainy",
        "road_type": "tunnel",
        "time_of_day": "night",
        "city": "合肥",
        "speed_kmh": 40,
        "risk_score": 0.8,
        "tags": "|construction|",
    }
    record = ScenarioRecord.from_mapping(payload)
    assert record.tags == ("construction",)
    assert record.record_id == "clip-9#42"

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(payload, ensure_ascii=False) + "\n# comment line\n\n",
        encoding="utf-8",
    )
    loaded = ScenarioRecord.from_jsonl(manifest)
    assert loaded == [record]


def test_from_jsonl_reports_bad_line(tmp_path: Path) -> None:
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text('{"clip_id": "c", "frame_ts": 1}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        ScenarioRecord.from_jsonl(manifest)