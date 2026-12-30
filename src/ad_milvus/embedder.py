"""Text/scene encoders and the pluggable embedder registry.

Production visual-text retrieval uses SigLIP / SigLIP 2 as the primary aligned
image-text encoder (DINOv2 can be added later as an extra image-only vector for
spatial structure / near-duplicate retrieval).  ``HashingEmbedder`` remains the
deterministic offline fallback so the retrieval pipeline can be unit-tested in
CI without downloading model weights.

Third-party encoders can be plugged in without modifying the CLI or pipeline::

    from ad_milvus.embedder import register_embedder

    def build_my_encoder(*, dim, model_name=None, image_root=None):
        return MyEncoder(dim=dim)

    register_embedder("my_encoder", build_my_encoder, default_dim=1024)
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence

from .errors import ConfigurationError, EmbeddingError
from .registry import Registry

if TYPE_CHECKING:
    from .models import ScenarioRecord

logger = logging.getLogger(__name__)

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


def _check_vector(vector: Sequence[float], *, dim: int, source: str) -> list[float]:
    values = [float(value) for value in vector]
    if len(values) != dim:
        raise EmbeddingError(f"{source} returned vector dim={len(values)}, expected {dim}")
    if not all(math.isfinite(value) for value in values):
        raise EmbeddingError(f"{source} returned non-finite embedding values")
    return values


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

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def encode_scene(self, record: "ScenarioRecord") -> list[float]:
        return self._encode(scene_hint(record))

    def encode_scenes(self, records: Sequence["ScenarioRecord"]) -> list[list[float]]:
        return [self._encode(scene_hint(record)) for record in records]


DEFAULT_SIGLIP_MODEL = "google/siglip2-base-patch16-224"
DEFAULT_SIGLIP_DIM = 768
DEFAULT_SIGLIP_BATCH_SIZE = 16


def _load_siglip_runtime() -> tuple[Any, Any, Any, Any]:
    """Import optional SigLIP runtime lazily so the base install stays light."""

    try:
        import torch
        from PIL import Image
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise EmbeddingError(
            "SiglipEmbedder requires optional dependencies; run "
            "`poetry install --with siglip` (or install torch, transformers, pillow, sentencepiece)"
        ) from exc
    return torch, Image, AutoModel, AutoProcessor


class SiglipEmbedder:
    """SigLIP / SigLIP 2 image-text encoder with a shared normalized vector space.

    Model weights are downloaded lazily on first use and loading is guarded by a
    lock so a shared embedder instance can be used from worker threads.  In
    addition to the single-item ``Embedder`` protocol it implements batched
    ``encode_texts`` / ``encode_scenes`` so large ingestion jobs amortize model
    invocation overhead while bounding per-call memory with ``batch_size``.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_SIGLIP_MODEL,
        dim: int = DEFAULT_SIGLIP_DIM,
        device: str | None = None,
        image_root: str | Path | None = None,
        batch_size: int = DEFAULT_SIGLIP_BATCH_SIZE,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer")
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self._model_name = model_name.strip()
        self._dim = int(dim)
        self._device_name = device
        self._image_root = Path(image_root) if image_root else None
        self._batch_size = int(batch_size)
        self._load_lock = threading.Lock()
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

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            torch, image_module, auto_model, auto_processor = _load_siglip_runtime()
            device_name = self._device_name
            if device_name is None:
                device_name = "cuda" if torch.cuda.is_available() else "cpu"
            device = torch.device(device_name)
            logger.info(
                "loading SigLIP model=%s device=%s dim=%d",
                self._model_name,
                device,
                self._dim,
            )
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

    def _normalize_batch(self, features: Any) -> list[list[float]]:
        torch = self._torch
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        features = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
        rows = features.detach().cpu().tolist()
        return [_check_vector(row, dim=self._dim, source="SiglipEmbedder") for row in rows]

    def _normalize(self, features: Any) -> list[float]:
        rows = self._normalize_batch(features)
        if len(rows) != 1:
            raise EmbeddingError(f"SiglipEmbedder expected one vector, got {len(rows)}")
        return rows[0]

    def _run_text_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self._ensure_loaded()
        torch = self._torch
        inputs = self._processor(
            text=list(texts),
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
        return self._normalize_batch(features)

    def encode_text(self, text: str) -> list[float]:
        return self._run_text_batch([text])[0]

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._run_text_batch(texts[start : start + self._batch_size]))
        return vectors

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

    def _run_scene_batch(self, records: Sequence["ScenarioRecord"]) -> list[list[float]]:
        self._ensure_loaded()
        torch = self._torch
        images: list[Any] = []
        for record in records:
            path = self.resolve_image_path(record)
            with self._pil_image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = self._processor(images=images, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self._model.get_image_features(**inputs)
        vectors = self._normalize_batch(features)
        if len(vectors) != len(records):
            raise EmbeddingError(
                f"SiglipEmbedder returned {len(vectors)} vectors for {len(records)} scenes"
            )
        return vectors

    def encode_scene(self, record: "ScenarioRecord") -> list[float]:
        return self._run_scene_batch([record])[0]

    def encode_scenes(self, records: Sequence["ScenarioRecord"]) -> list[list[float]]:
        if not records:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(records), self._batch_size):
            vectors.extend(self._run_scene_batch(records[start : start + self._batch_size]))
        return vectors


EMBEDDER_REGISTRY: Registry[Embedder] = Registry("embedder")


def _build_hashing_embedder(
    *,
    dim: int,
    model_name: str | None = None,
    image_root: str | Path | None = None,
) -> Embedder:
    del model_name, image_root
    return HashingEmbedder(dim=dim)


def _build_siglip_embedder(
    *,
    dim: int,
    model_name: str | None = None,
    image_root: str | Path | None = None,
) -> Embedder:
    return SiglipEmbedder(
        model_name=model_name or DEFAULT_SIGLIP_MODEL,
        dim=dim,
        image_root=image_root or None,
    )


def register_embedder(
    name: str,
    factory: Callable[..., Embedder],
    *,
    default_dim: int | None = None,
    aliases: tuple[str, ...] = (),
    replace: bool = False,
) -> None:
    """Register an embedder factory for use by ``create_embedder`` and the CLI.

    Factory callables receive keyword arguments ``dim``, ``model_name`` and
    ``image_root``.  They may ignore arguments they do not need as long as they
    accept them (for example with ``**_``).
    """

    EMBEDDER_REGISTRY.register(
        name,
        factory,
        default_dim=default_dim,
        aliases=aliases,
        replace=replace,
    )


def available_embedders() -> tuple[str, ...]:
    return EMBEDDER_REGISTRY.names()


def default_embedder_dim(name: str) -> int | None:
    return EMBEDDER_REGISTRY.default_dim(name)


def create_embedder(
    name: str,
    *,
    dim: int | None = None,
    model_name: str | None = None,
    image_root: str | Path | None = None,
) -> Embedder:
    """Instantiate an embedder by registered name (configuration-driven)."""

    try:
        entry = EMBEDDER_REGISTRY.get(name)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    resolved_dim = entry.default_dim if dim is None else int(dim)
    if resolved_dim is None:
        raise ConfigurationError(
            f"embedder {name!r} has no default_dim; configure AD_MILVUS_DIM explicitly"
        )
    if resolved_dim <= 0:
        raise ConfigurationError("embedding dim must be a positive integer")
    return entry.factory(dim=resolved_dim, model_name=model_name, image_root=image_root)


def encode_scenes_batch(
    embedder: Embedder,
    records: Sequence["ScenarioRecord"],
) -> list[list[float]]:
    """Use optional batched scene encoding with a safe per-record fallback."""

    batch_encoder = getattr(embedder, "encode_scenes", None)
    if callable(batch_encoder):
        vectors = batch_encoder(records)
    else:
        vectors = [embedder.encode_scene(record) for record in records]
    if len(vectors) != len(records):
        raise EmbeddingError(
            f"embedder returned {len(vectors)} scene vectors for {len(records)} records"
        )
    return [
        _check_vector(vector, dim=embedder.dim, source=type(embedder).__name__)
        for vector in vectors
    ]


register_embedder(
    "hashing",
    _build_hashing_embedder,
    default_dim=64,
    aliases=("hash",),
)
register_embedder(
    "siglip",
    _build_siglip_embedder,
    default_dim=DEFAULT_SIGLIP_DIM,
)