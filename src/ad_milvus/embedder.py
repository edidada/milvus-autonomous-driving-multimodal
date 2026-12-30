"""Text/scene encoders.

Production visual-text retrieval uses SigLIP / SigLIP 2 as the primary aligned
image-text encoder (DINOv2 can be added later as an extra image-only vector for
spatial structure / near-duplicate retrieval).  ``HashingEmbedder`` remains the
deterministic offline fallback so the retrieval pipeline can be unit-tested in
CI without downloading model weights.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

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


DEFAULT_SIGLIP_MODEL = "google/siglip2-base-patch16-224"
DEFAULT_SIGLIP_DIM = 768


def _load_siglip_runtime() -> tuple[Any, Any, Any, Any]:
    """Import optional SigLIP runtime lazily so the base install stays light."""

    try:
        import torch
        from PIL import Image
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise RuntimeError(
            "SiglipEmbedder requires optional dependencies; run "
            "`poetry install --with siglip` (or install torch, transformers, pillow, sentencepiece)"
        ) from exc
    return torch, Image, AutoModel, AutoProcessor


class SiglipEmbedder:
    """SigLIP / SigLIP 2 image-text encoder with a shared normalized vector space.

    Model weights are downloaded lazily on first use.  ``encode_text`` embeds a
    natural-language query; ``encode_scene`` embeds the frame image referenced by
    ``ScenarioRecord.image_uri`` (a local path, optionally relative to
    ``image_root``).  Both outputs are L2-normalized ``dim``-dimensional vectors
    so Milvus cosine/IP search behaves consistently with SigLIP's dot-product
    similarity.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_SIGLIP_MODEL,
        dim: int = DEFAULT_SIGLIP_DIM,
        device: str | None = None,
        image_root: str | Path | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer")
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        self._model_name = model_name.strip()
        self._dim = int(dim)
        self._device_name = device
        self._image_root = Path(image_root) if image_root else None
        self._torch: Any = None
        self._pil_image: Any = None
        self._processor: Any = None
        self._model: Any = None
        self._device: Any = None

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        torch, image_module, auto_model, auto_processor = _load_siglip_runtime()
        device_name = self._device_name
        if device_name is None:
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        processor = auto_processor.from_pretrained(self._model_name)
        model = auto_model.from_pretrained(self._model_name).to(device)
        model.eval()
        projection_dim = getattr(getattr(model, "config", None), "projection_dim", None)
        if projection_dim is not None and int(projection_dim) != self._dim:
            raise ValueError(
                f"model {self._model_name} projection_dim={projection_dim} "
                f"does not match configured dim={self._dim}"
            )
        self._torch = torch
        self._pil_image = image_module
        self._processor = processor
        self._model = model
        self._device = device

    def _normalize(self, features: Any) -> list[float]:
        torch = self._torch
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        features = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
        return [float(value) for value in features[0].detach().cpu().tolist()]

    def encode_text(self, text: str) -> list[float]:
        self._ensure_loaded()
        torch = self._torch
        inputs = self._processor(
            text=[text],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
        return self._normalize(features)

    def resolve_image_path(self, record: "ScenarioRecord") -> Path:
        raw = record.image_uri.strip()
        if not raw:
            raise FileNotFoundError(f"empty image_uri for {record.record_id}")
        if "://" in raw:
            raise ValueError(
                f"SiglipEmbedder needs a local image path, got URI {raw!r} for {record.record_id}"
            )
        candidates = [Path(raw)]
        if self._image_root is not None:
            candidates.append(self._image_root / raw)
            candidates.append(self._image_root / Path(raw).name)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"image not found for {record.record_id}: {raw!r} "
            f"(image_root={str(self._image_root) if self._image_root else None})"
        )

    def encode_scene(self, record: "ScenarioRecord") -> list[float]:
        self._ensure_loaded()
        torch = self._torch
        path = self.resolve_image_path(record)
        with self._pil_image.open(path) as image:
            rgb = image.convert("RGB")
        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self._model.get_image_features(**inputs)
        return self._normalize(features)