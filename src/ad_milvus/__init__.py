"""Milvus-powered multimodal scenario retrieval for autonomous driving."""

from .bdd100k import iter_bdd100k_labels
from .embedder import (
    DEFAULT_SIGLIP_MODEL,
    Embedder,
    HashingEmbedder,
    SiglipEmbedder,
    available_embedders,
    create_embedder,
    register_embedder,
)
from .errors import (
    AdMilvusError,
    ConfigurationError,
    DataValidationError,
    EmbeddingError,
    StoreError,
)
from .filters import ScenarioFilter
from .memory_store import InMemoryScenarioStore
from .milvus_store import MilvusScenarioStore, MilvusStoreConfig
from .mining import CornerCase, CornerCaseMiner
from .models import ScenarioRecord
from .pipeline import ScenarioIndexer, ScenarioRetriever, SearchResult
from .query import ParsedQuery, parse_query
from .store import EmbeddedScenario, ScenarioStore, SearchHit

__version__ = "0.2.0"

__all__ = [
    "AdMilvusError",
    "ConfigurationError",
    "CornerCase",
    "CornerCaseMiner",
    "DEFAULT_SIGLIP_MODEL",
    "DataValidationError",
    "EmbeddedScenario",
    "Embedder",
    "EmbeddingError",
    "HashingEmbedder",
    "InMemoryScenarioStore",
    "MilvusScenarioStore",
    "MilvusStoreConfig",
    "ParsedQuery",
    "ScenarioFilter",
    "ScenarioIndexer",
    "ScenarioRecord",
    "ScenarioRetriever",
    "ScenarioStore",
    "SearchHit",
    "SearchResult",
    "SiglipEmbedder",
    "StoreError",
    "__version__",
    "available_embedders",
    "create_embedder",
    "iter_bdd100k_labels",
    "parse_query",
    "register_embedder",
]