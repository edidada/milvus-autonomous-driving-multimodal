"""Corner-case mining and data-reflow export for autonomous-driving clips."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .models import ScenarioRecord
from .store import ScenarioStore


@dataclass(frozen=True)
class CornerCase:
    record: ScenarioRecord
    score: float
    reasons: tuple[str, ...]


class CornerCaseMiner:
    """Rank rare and risky frames for corner-case mining / data reflow.

    Score = 0.45 * combo_rarity + 0.25 * tag_rarity + 0.30 * risk_score, where
    rarity of an item is ``1 / frequency`` in the scanned collection.
    """

    COMBO_WEIGHT = 0.45
    TAG_WEIGHT = 0.25
    RISK_WEIGHT = 0.30

    def __init__(self, store: ScenarioStore) -> None:
        self._store = store

    @staticmethod
    def _combo(record: ScenarioRecord) -> tuple[str, str, str]:
        return (record.weather, record.road_type, record.time_of_day)

    def mine(
        self,
        top_n: int = 10,
        min_risk_score: float = 0.0,
        dedupe_clip: bool = True,
    ) -> list[CornerCase]:
        if top_n <= 0:
            raise ValueError("top_n must be a positive integer")
        if not 0.0 <= min_risk_score <= 1.0:
            raise ValueError("min_risk_score must be within [0, 1]")

        records = self._store.scan()
        if not records:
            return []

        combo_counts = Counter(self._combo(record) for record in records)
        tag_counts = Counter(tag for record in records for tag in record.tags)

        candidates: list[CornerCase] = []
        for record in records:
            if record.risk_score < min_risk_score:
                continue
            combo = self._combo(record)
            combo_count = combo_counts[combo]
            combo_rarity = 1.0 / combo_count
            tag_rarity = (
                sum(1.0 / tag_counts[tag] for tag in record.tags) / len(record.tags)
                if record.tags
                else 0.0
            )
            risk = min(max(record.risk_score, 0.0), 1.0)
            score = (
                self.COMBO_WEIGHT * combo_rarity
                + self.TAG_WEIGHT * tag_rarity
                + self.RISK_WEIGHT * risk
            )
            reasons: list[str] = [
                f"场景组合 {combo[0]}/{combo[1]}/{combo[2]} 在库中出现 {combo_count} 次"
            ]
            rare_tags = [tag for tag in record.tags if tag_counts[tag] == 1]
            if rare_tags:
                reasons.append("稀有标签: " + ", ".join(rare_tags))
            if risk >= 0.6:
                reasons.append(f"高风险帧 risk_score={risk:.2f}")
            candidates.append(
                CornerCase(record=record, score=round(float(score), 6), reasons=tuple(reasons))
            )

        candidates.sort(key=lambda case: (-case.score, case.record.record_id))
        if dedupe_clip:
            seen_clips: set[str] = set()
            deduped: list[CornerCase] = []
            for case in candidates:
                if case.record.clip_id in seen_clips:
                    continue
                seen_clips.add(case.record.clip_id)
                deduped.append(case)
            candidates = deduped
        return candidates[:top_n]

    @staticmethod
    def export_reflow(cases: Sequence[CornerCase], output_path: str | Path) -> int:
        """Write a JSONL reflow manifest consumed by the annotation pipeline."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with path.open("w", encoding="utf-8") as handle:
            for case in cases:
                payload = {
                    "schema_version": "reflow.v1",
                    "clip_id": case.record.clip_id,
                    "frame_ts": case.record.frame_ts,
                    "image_uri": case.record.image_uri,
                    "priority_score": case.score,
                    "pseudo_labels": {
                        "weather": case.record.weather,
                        "road_type": case.record.road_type,
                        "time_of_day": case.record.time_of_day,
                        "tags": list(case.record.tags),
                    },
                    "review_required": True,
                    "reasons": list(case.reasons),
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                written += 1
        return written