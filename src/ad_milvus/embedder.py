"""Text/scene encoders.

In production the vectors come from an aligned vision-language encoder (for
example CLIP / Chinese-CLIP / InternVL).  This repository ships a deterministic
signed feature-hashing encoder so the whole retrieval pipeline can be built and
tested in CI without downloading model weights.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .models import ScenarioRecord

_LATIN_WORD = re.compile(r"[a-zA-Z0-9]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


class Embedder(Protocol):
    """Shared embedding space for query text and driving scene frames."""

    @property
    def dim(self) -> int: ...

    def encode_text(self, text: str) -> list[float]: ...

    def encode_scene(self, record: "ScenarioRecord") -> list[float]: ...


def scene_hint(record: "ScenarioRecord") -> str:
    """Textual description of the visual scene used by the offline encoder."""

    parts = [
        record.caption,
        record.weather,
        record.road_type,
        record.time_of_day,
        *record.tags,
    ]
    return " ".join(part for part in parts if part and part != "unknown")


class HashingEmbedder:
    """Deterministic encoder based on signed feature hashing.

    Latin words and CJK unigrams/bigrams are hashed into a fixed-size vector and
    L2-normalised.  Texts describing similar scenes share more tokens and thus
    obtain a higher cosine similarity, which makes it suitable as an offline
    stand-in for a real multimodal encoder.
    """

    def __init__(self, dim: int = 64) -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer")
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        lowered = text.lower()
        tokens = _LATIN_WORD.findall(lowered)
        for run in _CJK_RUN.findall(lowered):
            tokens.extend(run)
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
        return tokens

    def _encode(self, text: str) -> list[float]:
        vector = [0.0] * self._dim
        for token in self._tokens(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    def encode_text(self, text: str) -> list[float]:
        return self._encode(text)

    def encode_scene(self, record: "ScenarioRecord") -> list[float]:
        return self._encode(scene_hint(record))