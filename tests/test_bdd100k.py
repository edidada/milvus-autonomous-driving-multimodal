from __future__ import annotations

import json
from pathlib import Path

import pytest

from ad_milvus import (
    HashingEmbedder,
    InMemoryScenarioStore,
    ScenarioIndexer,
    ScenarioRecord,
    ScenarioRetriever,
)
from ad_milvus.bdd100k import (
    convert_bdd100k,
    entry_to_record,
    estimate_risk,
    load_bdd100k_labels,
)
from ad_milvus.cli import main


def _entry(**overrides):
    data = {
        "name": "abc-123.jpg",
        "timestamp": 10000,
        "attributes": {"weather": "rainy", "scene": "city street", "timeofday": "night"},
        "labels": [
            {"category": "person", "attributes": {}},
            {"category": "car", "attributes": {}},
            {
                "category": "traffic light",
                "attributes": {"trafficLightColor": "red"},
            },
        ],
    }
    data.update(overrides)
    return data


def test_entry_to_record_maps_attributes_and_labels() -> None:
    record = entry_to_record(_entry(), image_dir="bdd/images/10k/val")
    assert record.clip_id == "abc-123"
    assert record.frame_ts == 10000
    assert record.image_uri == "bdd/images/10k/val/abc-123.jpg"
    assert record.weather == "rainy"
    assert record.road_type == "urban"
    assert record.time_of_day == "night"
    assert record.city == "unknown"
    assert record.speed_kmh == 0.0
    assert record.tags == ("car", "pedestrian", "red_light", "traffic_light")
    assert record.caption == "雨天城市道路夜晚，画面中有小汽车、行人、交通灯"
    assert record.risk_score == pytest.approx(0.80)
    assert record.record_id == "abc-123#10000"


def test_entry_to_record_maps_clear_highway_and_counts() -> None:
    entry = _entry(
        name="highway-case.jpg",
        timestamp=20000,
        attributes={"weather": "clear", "scene": "highway", "timeofday": "daytime"},
        labels=[
            {"category": "car", "attributes": {}},
            {"category": "car", "attributes": {}},
            {"category": "truck", "attributes": {}},
        ],
    )
    record = entry_to_record(entry)
    assert record.weather == "sunny"
    assert record.road_type == "highway"
    assert record.time_of_day == "day"
    assert record.tags == ("car", "truck")
    assert record.caption == "晴天高速公路白天，画面中有小汽车×2、大货车"
    assert record.risk_score == pytest.approx(0.30)


def test_entry_to_record_handles_undefined_attributes_and_missing_labels() -> None:
    entry = {
        "name": "empty.jpg",
        "attributes": {"weather": "undefined", "scene": "undefined", "timeofday": "undefined"},
    }
    record = entry_to_record(entry)
    assert record.weather == "unknown"
    assert record.road_type == "unknown"
    assert record.time_of_day == "unknown"
    assert record.tags == ()
    assert record.caption == "未知场景，画面中未标注目标"
    assert record.risk_score == pytest.approx(0.15)
    assert record.frame_ts == 0


def test_entry_to_record_partly_cloudy_dusk_and_yellow_light() -> None:
    entry = _entry(
        name="dusk.jpg",
        attributes={"weather": "partly cloudy", "scene": "parking lot", "timeofday": "dawn/dusk"},
        labels=[
            {"category": "rider", "attributes": {}},
            {"category": "bike", "attributes": {}},
            {
                "category": "traffic light",
                "attributes": {"trafficLightColor": "yellow"},
            },
            "not-a-mapping",
        ],
    )
    record = entry_to_record(entry)
    assert record.weather == "partly_cloudy"
    assert record.road_type == "parking"
    assert record.time_of_day == "dusk"
    assert "cyclist" in record.tags
    assert "bicycle" in record.tags
    assert "yellow_light" in record.tags
    assert record.caption.startswith("多云停车场傍晚")
    assert record.risk_score == pytest.approx(0.50)


def test_entry_to_record_supports_det_20_category_names() -> None:
    entry = _entry(
        name="det20.jpg",
        labels=[
            {"category": "pedestrian", "attributes": {}},
            {"category": "motorcycle", "attributes": {}},
            {"category": "bicycle", "attributes": {}},
            {"category": "traffic sign", "attributes": {}},
        ],
    )
    record = entry_to_record(entry)
    assert record.tags == (
        "bicycle",
        "motorcycle",
        "pedestrian",
        "traffic_sign",
    )
    assert "行人" in record.caption
    assert "自行车" in record.caption
    assert "摩托车" in record.caption
    assert record.risk_score == pytest.approx(0.70)
    assert record.caption == "雨天城市道路夜晚，画面中有自行车、摩托车、行人、交通标志"


def test_entry_to_record_rejects_invalid_entries() -> None:
    with pytest.raises(ValueError):
        entry_to_record({"name": "  "})
    with pytest.raises(ValueError):
        entry_to_record(_entry(timestamp="not-a-number"))


def test_estimate_risk_caps_at_maximum() -> None:
    score = estimate_risk(
        "rainy",
        "tunnel",
        "night",
        ("pedestrian", "truck", "red_light"),
    )
    assert score == pytest.approx(0.95)
    assert 0.0 <= score <= 1.0


def test_convert_bdd100k_writes_canonical_jsonl(tmp_path: Path) -> None:
    labels_path = tmp_path / "bdd100k_labels_images_val.json"
    entries = [
        _entry(),
        _entry(
            name="highway-case.jpg",
            attributes={"weather": "clear", "scene": "highway", "timeofday": "daytime"},
            labels=[{"category": "car", "attributes": {}}],
        ),
    ]
    labels_path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")

    assert load_bdd100k_labels(labels_path) == entries
    output = tmp_path / "nested" / "manifest.jsonl"
    assert convert_bdd100k(labels_path, output, image_dir="bdd100k/images/10k/val") == 2
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["clip_id"] == "abc-123"
    assert first["tags"] == ["car", "pedestrian", "red_light", "traffic_light"]
    assert first["image_uri"] == "bdd100k/images/10k/val/abc-123.jpg"
    records = ScenarioRecord.from_jsonl(output)
    assert len(records) == 2
    assert records[0] == entry_to_record(entries[0], image_dir="bdd100k/images/10k/val")

    limited = tmp_path / "limited.jsonl"
    assert convert_bdd100k(labels_path, limited, limit=1) == 1
    assert len(limited.read_text(encoding="utf-8").splitlines()) == 1


def test_entry_to_record_accepts_hf_metadata_row_and_ignores_polygons() -> None:
    row = {
        "file_name": "hf-val-frame.jpg",
        "weather": "rainy",
        "scene": "city street",
        "timeofday": "night",
        "objects": [
            {"category": "traffic light", "box2d": [1, 2, 3, 4], "traffic_light_color": "red"},
            {"category": "car", "box2d": [5, 6, 7, 8]},
            {"category": "lane/divider_white_u", "box2d": [0, 0, 0, 0]},
            {"category": "area/drivable", "box2d": [0, 0, 0, 0]},
        ],
    }
    record = entry_to_record(row, image_dir="images/val")
    assert record.clip_id == "hf-val-frame"
    assert record.image_uri == "images/val/hf-val-frame.jpg"
    assert record.weather == "rainy"
    assert record.road_type == "urban"
    assert record.time_of_day == "night"
    assert record.tags == ("car", "red_light", "traffic_light")
    assert "lane" not in record.tags
    assert "area" not in record.tags


def test_load_bdd100k_labels_supports_jsonl_and_per_image_json(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "metadata.jsonl"
    row = {
        "file_name": "frame-a.jpg",
        "weather": "clear",
        "scene": "highway",
        "timeofday": "daytime",
        "objects": [{"category": "car", "box2d": [0, 0, 10, 10]}],
    }
    jsonl_path.write_text(
        json.dumps(row, ensure_ascii=False) + "\n\n", encoding="utf-8"
    )
    assert load_bdd100k_labels(jsonl_path) == [row]

    per_image = tmp_path / "frame-a.json"
    per_image.write_text(
        json.dumps(
            {
                "name": "frame-a.jpg",
                "attributes": {"weather": "clear", "scene": "highway", "timeofday": "daytime"},
                "frames": [
                    {
                        "timestamp": 10000,
                        "objects": [
                            {"category": "car", "attributes": {}},
                            {"category": "lane/divider_white_u", "attributes": {}},
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    entries = load_bdd100k_labels(per_image)
    assert len(entries) == 1
    record = entry_to_record(entries[0])
    assert record.clip_id == "frame-a"
    assert record.frame_ts == 10000
    assert record.tags == ("car",)

    dir_path = tmp_path / "labels_dir"
    dir_path.mkdir()
    (dir_path / "frame-a.json").write_text(per_image.read_text(encoding="utf-8"), encoding="utf-8")
    assert len(load_bdd100k_labels(dir_path)) == 1


def test_convert_bdd100k_validation(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_bdd100k_labels(labels_path)
    with pytest.raises(ValueError):
        convert_bdd100k(labels_path, tmp_path / "out.jsonl", limit=0)

    good = tmp_path / "good.json"
    good.write_text(json.dumps([_entry(), "not-an-object"]), encoding="utf-8")
    with pytest.raises(ValueError, match="entry 2"):
        convert_bdd100k(good, tmp_path / "out.jsonl")


def test_cli_convert_bdd100k_and_memory_retrieval(tmp_path: Path, capsys) -> None:
    labels_path = tmp_path / "bdd100k_labels_images_val.json"
    labels_path.write_text(
        json.dumps(
            [
                _entry(
                    name="rainy-night-person.jpg",
                    labels=[{"category": "person", "attributes": {}}],
                ),
                _entry(
                    name="sunny-day-highway.jpg",
                    attributes={"weather": "clear", "scene": "highway", "timeofday": "daytime"},
                    labels=[{"category": "car", "attributes": {}}],
                ),
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "bdd100k_val_scenarios.jsonl"
    code = main(
        [
            "convert-bdd100k",
            "--labels",
            str(labels_path),
            "--split",
            "val",
            "--output",
            str(manifest),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["converted"] == 2
    assert payload["image_dir"] == "bdd100k/images/10k/val"

    records = ScenarioRecord.from_jsonl(manifest)
    embedder = HashingEmbedder(dim=64)
    store = InMemoryScenarioStore()
    ScenarioIndexer(store, embedder).index(records)
    result = ScenarioRetriever(store, embedder).search("雨夜城市道路行人", top_k=1)
    assert result.hits[0].record.clip_id == "rainy-night-person"
    assert result.parsed.filters.weather == ("rainy",)
    assert result.parsed.filters.road_type == ("urban",)
    assert result.parsed.filters.required_tags == ("pedestrian",)