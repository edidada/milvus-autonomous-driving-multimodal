from __future__ import annotations

import json
from pathlib import Path

import pytest

from ad_milvus import (
    CornerCaseMiner,
    HashingEmbedder,
    InMemoryScenarioStore,
    ScenarioIndexer,
    ScenarioRecord,
)


def _record(
    clip_id: str,
    frame_ts: int,
    *,
    weather: str,
    road_type: str,
    time_of_day: str,
    risk_score: float,
    tags: tuple[str, ...],
) -> ScenarioRecord:
    return ScenarioRecord(
        clip_id=clip_id,
        frame_ts=frame_ts,
        image_uri=f"s3://ad-data/{clip_id}/{frame_ts}.jpg",
        caption=f"{weather} {road_type} {time_of_day} 驾驶场景",
        weather=weather,
        road_type=road_type,
        time_of_day=time_of_day,
        city="合肥",
        speed_kmh=30.0,
        risk_score=risk_score,
        tags=tags,
    )


@pytest.fixture()
def mining_store() -> InMemoryScenarioStore:
    embedder = HashingEmbedder(dim=32)
    store = InMemoryScenarioStore()
    records = [
        _record(
            "clip-common",
            index,
            weather="sunny",
            road_type="urban",
            time_of_day="day",
            risk_score=0.2,
            tags=("pedestrian",),
        )
        for index in range(4)
    ]
    records.extend(
        [
            _record(
                "clip-rare",
                100,
                weather="snowy",
                road_type="mountain",
                time_of_day="dawn",
                risk_score=0.95,
                tags=("obstacle",),
            ),
            _record(
                "clip-rare",
                200,
                weather="snowy",
                road_type="mountain",
                time_of_day="dawn",
                risk_score=0.4,
                tags=("obstacle",),
            ),
        ]
    )
    ScenarioIndexer(store, embedder).index(records)
    return store


def test_mining_ranks_rare_and_risky_frame(mining_store: InMemoryScenarioStore) -> None:
    miner = CornerCaseMiner(mining_store)
    cases = miner.mine(top_n=10)
    assert cases[0].record.record_id == "clip-rare#100"
    assert cases[0].score == pytest.approx(0.45 * 0.5 + 0.25 * 0.5 + 0.3 * 0.95)
    assert any("场景组合" in reason for reason in cases[0].reasons)
    assert any("稀有标签" in reason for reason in cases[0].reasons)
    assert any("高风险帧" in reason for reason in cases[0].reasons)
    scores = [case.score for case in cases]
    assert scores == sorted(scores, reverse=True)


def test_mining_dedupes_clip_and_respects_top_n(mining_store: InMemoryScenarioStore) -> None:
    miner = CornerCaseMiner(mining_store)
    cases = miner.mine(top_n=2)
    assert len(cases) == 2
    assert [case.record.clip_id for case in cases].count("clip-rare") == 1
    assert cases[0].record.frame_ts == 100

    all_cases = miner.mine(top_n=10, dedupe_clip=False)
    assert [case.record.clip_id for case in all_cases].count("clip-rare") == 2


def test_mining_min_risk_filter(mining_store: InMemoryScenarioStore) -> None:
    miner = CornerCaseMiner(mining_store)
    cases = miner.mine(top_n=10, min_risk_score=0.9)
    assert [case.record.record_id for case in cases] == ["clip-rare#100"]


def test_mining_empty_store_and_validation() -> None:
    miner = CornerCaseMiner(InMemoryScenarioStore())
    assert miner.mine() == []
    with pytest.raises(ValueError):
        miner.mine(top_n=0)
    with pytest.raises(ValueError):
        miner.mine(min_risk_score=2.0)


def test_export_reflow_manifest(mining_store: InMemoryScenarioStore, tmp_path: Path) -> None:
    miner = CornerCaseMiner(mining_store)
    cases = miner.mine(top_n=2)
    output = tmp_path / "nested" / "reflow.jsonl"
    written = CornerCaseMiner.export_reflow(cases, output)
    assert written == 2
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["schema_version"] == "reflow.v1"
    assert first["clip_id"] == "clip-rare"
    assert first["frame_ts"] == 100
    assert first["review_required"] is True
    assert first["pseudo_labels"]["weather"] == "snowy"
    assert first["pseudo_labels"]["tags"] == ["obstacle"]
    assert first["reasons"]