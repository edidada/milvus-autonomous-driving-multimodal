"""Milvus-powered multimodal scenario retrieval for autonomous driving."""

from .embedder import DEFAULT_SIGLIP_MODEL, Embedder, HashingEmbedder, SiglipEmbedder
from .filters import ScenarioFilter
from .memory_store import InMemoryScenarioStore
from .milvus_store import MilvusScenarioStore, MilvusStoreConfig
from .mining import CornerCase, CornerCaseMiner
from .models import ScenarioRecord
from .pipeline import ScenarioIndexer, ScenarioRetriever, SearchResult
from .query import ParsedQuery, parse_query
from .store import EmbeddedScenario, ScenarioStore, SearchHit

__version__ = "0.1.0"

__all__ = [
    "CornerCase",
    "CornerCaseMiner",
    "DEFAULT_SIGLIP_MODEL",
    "EmbeddedScenario",
    "Embedder",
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
    "__version__",
    "parse_query",
]
