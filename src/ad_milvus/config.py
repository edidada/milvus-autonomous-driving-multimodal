"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

DEFAULT_MILVUS_URI = "http://localhost:19530"
DEFAULT_COLLECTION = "ad_scenarios"
DEFAULT_EMBEDDING_DIM = 64
DEFAULT_TOP_K = 5
DEFAULT_EMBEDDER = "hashing"
DEFAULT_SIGLIP_MODEL = "google/siglip2-base-patch16-224"
SIGLIP_EMBEDDING_DIM = 768
SUPPORTED_EMBEDDERS = ("hashing", "siglip")


@dataclass(frozen=True)
class Settings:
    """Connection and retrieval settings for the Milvus backend."""

    milvus_uri: str = DEFAULT_MILVUS_URI
    milvus_token: str = ""
    collection_name: str = DEFAULT_COLLECTION
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    default_top_k: int = DEFAULT_TOP_K
    embedder: str = DEFAULT_EMBEDDER
    siglip_model: str = DEFAULT_SIGLIP_MODEL
    image_root: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        embedder = source.get("AD_EMBEDDER", DEFAULT_EMBEDDER).strip().lower()
        if embedder not in SUPPORTED_EMBEDDERS:
            raise ValueError(
                f"AD_EMBEDDER must be one of {', '.join(SUPPORTED_EMBEDDERS)}"
            )
        raw_dim = source.get("AD_MILVUS_DIM")
        if raw_dim is None:
            embedding_dim = SIGLIP_EMBEDDING_DIM if embedder == "siglip" else DEFAULT_EMBEDDING_DIM
        else:
            embedding_dim = int(raw_dim)
        default_top_k = int(source.get("AD_MILVUS_TOP_K", str(DEFAULT_TOP_K)))
        if embedding_dim <= 0:
            raise ValueError("AD_MILVUS_DIM must be a positive integer")
        if default_top_k <= 0:
            raise ValueError("AD_MILVUS_TOP_K must be a positive integer")
        return cls(
            milvus_uri=source.get("AD_MILVUS_URI", DEFAULT_MILVUS_URI),
            milvus_token=source.get("AD_MILVUS_TOKEN", ""),
            collection_name=source.get("AD_MILVUS_COLLECTION", DEFAULT_COLLECTION),
            embedding_dim=embedding_dim,
            default_top_k=default_top_k,
            embedder=embedder,
            siglip_model=source.get("AD_SIGLIP_MODEL", DEFAULT_SIGLIP_MODEL),
            image_root=source.get("AD_IMAGE_ROOT", ""),
        )
