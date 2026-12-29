"""Auto-labeling: propagate structured labels from nearest labeled frames."""

from __future__ import annotations

from dataclasses import dataclass

from .pipeline import ScenarioRetriever


@dataclass(frozen=True)
class PseudoLabelResult:
    caption: str
    tags: tuple[str, ...]
    weather: str | None
    road_type: str | None
    time_of_day: str | None
    confidence: float
    neighbor_ids: tuple[str, ...]


class AutoLabeler:
    """Suggest pseudo labels by weighted voting over retrieved neighbors."""

    def __init__(self, retriever: ScenarioRetriever, top_k: int = 5, min_share: float = 0.5) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if not 0.0 < min_share <= 1.0:
            raise ValueError("min_share must be within (0, 1]")
        self._retriever = retriever
        self._top_k = top_k
        self._min_share = min_share

    def suggest(self, caption: str) -> PseudoLabelResult:
        cleaned = caption.strip()
        if not cleaned:
            raise ValueError("caption must not be empty")
        result = self._retriever.search(cleaned, top_k=self._top_k)
        hits = result.hits
        if not hits:
            return PseudoLabelResult(cleaned, (), None, None, None, 0.0, ())

        weights = [max(hit.score, 0.0) for hit in hits]
        total = sum(weights)
        if total <= 0.0:
            weights = [1.0 for _ in hits]
            total = float(len(hits))

        tag_weights: dict[str, float] = {}
        attr_weights: dict[str, dict[str, float]] = {
            "weather": {},
            "road_type": {},
            "time_of_day": {},
        }
        for hit, weight in zip(hits, weights):
            for tag in hit.record.tags:
                tag_weights[tag] = tag_weights.get(tag, 0.0) + weight
            for name, scores in attr_weights.items():
                value = getattr(hit.record, name)
                if value and value != "unknown":
                    scores[value] = scores.get(value, 0.0) + weight

        winning_weights: list[float] = []
        tags: list[str] = []
        for tag in sorted(tag_weights):
            if tag_weights[tag] / total >= self._min_share:
                tags.append(tag)
                winning_weights.append(tag_weights[tag])

        chosen: dict[str, str | None] = {}
        for name, scores in attr_weights.items():
            if not scores:
                chosen[name] = None
                continue
            value, weight = max(scores.items(), key=lambda item: (item[1], item[0]))
            if weight / total >= self._min_share:
                chosen[name] = value
                winning_weights.append(weight)
            else:
                chosen[name] = None

        confidence = max(winning_weights) / total if winning_weights else 0.0
        return PseudoLabelResult(
            caption=cleaned,
            tags=tuple(tags),
            weather=chosen["weather"],
            road_type=chosen["road_type"],
            time_of_day=chosen["time_of_day"],
            confidence=round(float(confidence), 6),
            neighbor_ids=tuple(hit.record_id for hit in hits),
        )