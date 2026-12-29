from __future__ import annotations

from pathlib import Path

import pytest

from ad_milvus import (
    HashingEmbedder,
    InMemoryScenarioStore,
    ScenarioIndexer,
    ScenarioRecord,
)


@pytest.fixture(scope="session")
def sample_data_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "sample_scenarios.jsonl"


@pytest.fixture()
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=64)


@pytest.fixture()
def records() -> list[ScenarioRecord]:
    return [
        ScenarioRecord(
            clip_id="clip-rain",
            frame_ts=1000,
            image_uri="s3://ad-data/clip-rain/1000.jpg",
            caption="雨夜隧道口施工区，锥桶占道，车辆减速绕行",
            weather="rainy",
            road_type="tunnel",
            time_of_day="night",
            city="合肥",
            speed_kmh=38.5,
            risk_score=0.95,
            tags=("construction", "puddle"),
        ),
        ScenarioRecord(
            clip_id="clip-rain-2",
            frame_ts=2000,
            image_uri="s3://ad-data/clip-rain-2/2000.jpg",
            caption="雨夜隧道内施工车道封闭，前方货车紧急制动",
            weather="rainy",
            road_type="tunnel",
            time_of_day="night",
            city="合肥",
            speed_kmh=45.0,
            risk_score=0.88,
            tags=("construction", "hard_brake", "truck"),
        ),
        ScenarioRecord(
            clip_id="clip-sunny",
            frame_ts=3000,
            image_uri="s3://ad-data/clip-sunny/3000.jpg",
            caption="晴天城市道路路口行人横穿，车辆礼让",
            weather="sunny",
            road_type="urban",
            time_of_day="day",
            city="上海",
            speed_kmh=28.0,
            risk_score=0.42,
            tags=("pedestrian",),
        ),
        ScenarioRecord(
            clip_id="clip-snow",
            frame_ts=4000,
            image_uri="s3://ad-data/clip-snow/4000.jpg",
            caption="雪天高速公路大货车变道，后方车辆急刹",
            weather="snowy",
            road_type="highway",
            time_of_day="night",
            city="沈阳",
            speed_kmh=82.0,
            risk_score=0.8,
            tags=("truck", "hard_brake"),
        ),
    ]


@pytest.fixture()
def memory_store(records: list[ScenarioRecord], embedder: HashingEmbedder) -> InMemoryScenarioStore:
    store = InMemoryScenarioStore()
    ScenarioIndexer(store, embedder).index(records)
    return store