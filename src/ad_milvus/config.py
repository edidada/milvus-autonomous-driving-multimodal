"""Runtime configuration loaded from environment variables.

All knobs are validated up-front with actionable error messages so a deployment
fails fast instead of surfacing cryptic errors mid-ingestion.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

from .embedder import (
    DEFAULT_SIGLIP_MODEL,
    available_embedders,
    default_embedder_dim,
)
from .errors import ConfigurationError

if TYPE_CHECKING:
    from .milvus_store import MilvusStoreConfig

DEFAULT_MILVUS_URI = "http://localhost:19530"
DEFAULT_COLLECTION = "ad_scenarios"
DEFAULT_EMBEDDING_DIM = 64
DEFAULT_TOP_K = 5
DEFAULT_EMBEDDER = "hashing"
SIGLIP_EMBEDDING_DIM = 768
DEFAULT_SEARCH_MODE = "hybrid"
DEFAULT_INGEST_BATCH_SIZE = 16
DEFAULT_MILVUS_MAX_RETRIES = 2
DEFAULT_MILVUS_RETRY_BACKOFF_SECONDS = 0.5
DEFAULT_LOG_LEVEL = "INFO"
SUPPORTED_EMBEDDERS = available_embedders()
SUPPORTED_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
SUPPORTED_SEARCH_MODES = ("hybrid", "text", "image")


def _parse_int(
    source: Mapping[str, str],
    key: str,
    default: int,
    *,
    minimum: int | None = None,
) -> int:
    raw = source.get(key)
    if raw is None or not str(raw).strip():
        value = default
    else:
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"{key} must be an integer, got {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise ConfigurationError(f"{key} must be >= {minimum}, got {value}")
    return value


def _parse_float(
    source: Mapping[str, str],
    key: str,
    default: float,
    *,
    minimum: float | None = None,
) -> float:
    raw = source.get(key)
    if raw is None or not str(raw).strip():
        value = default
    else:
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"{key} must be a number, got {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise ConfigurationError(f"{key} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    """Connection, embedding, ingestion and observability settings."""

    milvus_uri: str = DEFAULT_MILVUS_URI
    milvus_token: str = ""
    collection_name: str = DEFAULT_COLLECTION
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    default_top_k: int = DEFAULT_TOP_K
    embedder: str = DEFAULT_EMBEDDER
    siglip_model: str = DEFAULT_SIGLIP_MODEL
    image_root: str = ""
    embedder_model: str = ""
    search_mode: str = DEFAULT_SEARCH_MODE
    ingest_batch_size: int = DEFAULT_INGEST_BATCH_SIZE
    milvus_max_retries: int = DEFAULT_MILVUS_MAX_RETRIES
    milvus_retry_backoff_seconds: float = DEFAULT_MILVUS_RETRY_BACKOFF_SECONDS
    log_level: str = DEFAULT_LOG_LEVEL

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ConfigurationError("embedding_dim must be a positive integer")
        if self.default_top_k <= 0:
            raise ConfigurationError("default_top_k must be a positive integer")
        if self.ingest_batch_size <= 0:
            raise ConfigurationError("ingest_batch_size must be a positive integer")
        if self.milvus_max_retries < 0:
            raise ConfigurationError("milvus_max_retries must be >= 0")
        if self.milvus_retry_backoff_seconds < 0:
            raise ConfigurationError("milvus_retry_backoff_seconds must be >= 0")
        if not str(self.milvus_uri).strip():
            raise ConfigurationError("milvus_uri must not be empty")
        if not str(self.collection_name).strip():
            raise ConfigurationError("collection_name must not be empty")
        if self.embedder not in available_embedders():
            raise ConfigurationError(
                f"AD_EMBEDDER must be one of {', '.join(available_embedders())}"
            )
        if self.search_mode not in SUPPORTED_SEARCH_MODES:
            raise ConfigurationError(
                f"AD_SEARCH_MODE must be one of {', '.join(SUPPORTED_SEARCH_MODES)}"
            )
        if self.log_level not in SUPPORTED_LOG_LEVELS:
            raise ConfigurationError(
                f"AD_LOG_LEVEL must be one of {', '.join(SUPPORTED_LOG_LEVELS)}"
            )

    @property
    def effective_embedder_model(self) -> str:
        """Generic model override, falling back to legacy ``AD_SIGLIP_MODEL``."""

        return self.embedder_model or self.siglip_model

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        embedder = source.get("AD_EMBEDDER", DEFAULT_EMBEDDER).strip().lower()
        if embedder not in available_embedders():
            raise ConfigurationError(
                f"AD_EMBEDDER must be one of {', '.join(available_embedders())}"
            )
        raw_dim = source.get("AD_MILVUS_DIM")
        if raw_dim is None or not str(raw_dim).strip():
            resolved_default = default_embedder_dim(embedder)
            if resolved_default is None:
                raise ConfigurationError(
                    f"AD_MILVUS_DIM is required for embedder {embedder!r} "
                    "(it has no registered default_dim)"
                )
            embedding_dim = resolved_default
        else:
            embedding_dim = _parse_int(source, "AD_MILVUS_DIM", 0, minimum=1)
        default_top_k = _parse_int(
            source,
            "AD_MILVUS_TOP_K",
            DEFAULT_TOP_K,
            minimum=1,
        )
        search_mode = source.get("AD_SEARCH_MODE", DEFAULT_SEARCH_MODE).strip().lower()
        log_level = source.get("AD_LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()
        return cls(
            milvus_uri=source.get("AD_MILVUS_URI", DEFAULT_MILVUS_URI).strip(),
            milvus_token=source.get("AD_MILVUS_TOKEN", ""),
            collection_name=source.get(
                "AD_MILVUS_COLLECTION", DEFAULT_COLLECTION
            ).strip(),
            embedding_dim=embedding_dim,
            default_top_k=default_top_k,
            embedder=embedder,
            siglip_model=source.get("AD_SIGLIP_MODEL", DEFAULT_SIGLIP_MODEL).strip(),
            image_root=source.get("AD_IMAGE_ROOT", "").strip(),
            embedder_model=source.get("AD_EMBEDDER_MODEL", "").strip(),
            search_mode=search_mode,
            ingest_batch_size=_parse_int(
                source,
                "AD_INGEST_BATCH_SIZE",
                DEFAULT_INGEST_BATCH_SIZE,
                minimum=1,
            ),
            milvus_max_retries=_parse_int(
                source,
                "AD_MILVUS_MAX_RETRIES",
                DEFAULT_MILVUS_MAX_RETRIES,
                minimum=0,
            ),
            milvus_retry_backoff_seconds=_parse_float(
                source,
                "AD_MILVUS_RETRY_BACKOFF_SECONDS",
                DEFAULT_MILVUS_RETRY_BACKOFF_SECONDS,
                minimum=0.0,
            ),
            log_level=log_level,
        )

    def to_milvus_store_config(self) -> "MilvusStoreConfig":
        from .milvus_store import MilvusStoreConfig

        return MilvusStoreConfig(
            uri=self.milvus_uri,
            token=self.milvus_token,
            collection_name=self.collection_name,
            dim=self.embedding_dim,
            max_retries=self.milvus_max_retries,
            retry_backoff_seconds=self.milvus_retry_backoff_seconds,
        )


def configure_logging(level: str = DEFAULT_LOG_LEVEL) -> None:
    """Configure stderr logging without polluting CLI JSON on stdout."""

    normalized = level.strip().upper()
    if normalized not in SUPPORTED_LOG_LEVELS:
        raise ConfigurationError(
            f"AD_LOG_LEVEL must be one of {', '.join(SUPPORTED_LOG_LEVELS)}"
        )
    logging.basicConfig(
        level=getattr(logging, normalized),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
        force=True,
    )