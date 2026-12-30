"""Domain-specific error hierarchy for the retrieval service.

Keeping configuration, validation, embedding and storage failures distinct lets
callers and the CLI map failures to stable exit codes / retry policies without
catching broad ``Exception`` types.
"""

from __future__ import annotations


class AdMilvusError(Exception):
    """Base class for all project-specific failures."""


class ConfigurationError(AdMilvusError, ValueError):
    """Invalid environment/runtime configuration."""


class DataValidationError(AdMilvusError, ValueError):
    """Invalid scenario record, manifest, filter or query payload."""


class EmbeddingError(AdMilvusError, RuntimeError):
    """Embedding backend is unavailable or returned invalid vectors."""


class StoreError(AdMilvusError, RuntimeError):
    """Vector store operation failed after retries."""