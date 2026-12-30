from __future__ import annotations

import json
from pathlib import Path

import pytest

from ad_milvus import __version__
from ad_milvus.cli import main
from ad_milvus.config import Settings


def test_version(capsys) -> None:
    assert main(["version"]) == 0
    assert __version__ in capsys.readouterr().out


def test_search_with_memory_backend(sample_data_path: Path, tmp_path: Path, capsys) -> None:
    output = tmp_path / "result.json"
    code = main(
        [
            "search",
            "--query",
            "雨夜隧道口的施工区",
            "--data",
            str(sample_data_path),
            "--top-k",
            "3",
            "--json-output",
            str(output),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["query"] == "雨夜隧道口的施工区"
    assert "雨夜" in payload["matched_keywords"]
    assert "隧道" in payload["matched_keywords"]
    assert 'weather == "rainy"' in payload["milvus_filter"]
    assert 'tags like "%|construction|%"' in payload["milvus_filter"]
    assert len(payload["hits"]) == 3
    assert payload["hits"][0]["clip_id"] == "clip-0001"
    assert payload["hits"][0]["score"] > 0
    assert all("construction" in hit["tags"] for hit in payload["hits"])
    assert json.loads(output.read_text(encoding="utf-8")) == payload


def test_mine_with_memory_backend_and_reflow(sample_data_path: Path, tmp_path: Path, capsys) -> None:
    reflow = tmp_path / "reflow.jsonl"
    code = main(
        [
            "mine",
            "--data",
            str(sample_data_path),
            "--top-n",
            "3",
            "--output",
            str(reflow),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scanned_records"] == 13
    assert payload["returned"] == 3
    assert payload["reflow_written"] == 3
    assert len(payload["cases"]) == 3
    lines = reflow.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert first["schema_version"] == "reflow.v1"
    assert first["review_required"] is True
    assert first["priority_score"] == payload["cases"][0]["score"]


def test_invalid_query_returns_error_code(sample_data_path: Path, capsys) -> None:
    code = main(["search", "--query", "   ", "--data", str(sample_data_path)])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_settings_from_env() -> None:
    defaults = Settings.from_env({})
    assert defaults.collection_name == "ad_scenarios"
    assert defaults.embedding_dim == 64
    custom = Settings.from_env(
        {
            "AD_MILVUS_URI": "http://milvus.internal:19530",
            "AD_MILVUS_TOKEN": "token",
            "AD_MILVUS_COLLECTION": "driving_scenarios",
            "AD_MILVUS_DIM": "128",
            "AD_MILVUS_TOP_K": "8",
        }
    )
    assert custom.milvus_uri == "http://milvus.internal:19530"
    assert custom.milvus_token == "token"
    assert custom.collection_name == "driving_scenarios"
    assert custom.embedding_dim == 128
    assert custom.default_top_k == 8


def test_settings_siglip_embedder_defaults() -> None:
    settings = Settings.from_env({"AD_EMBEDDER": "siglip"})
    assert settings.embedder == "siglip"
    assert settings.embedding_dim == 768
    assert settings.siglip_model == "google/siglip2-base-patch16-224"
    custom = Settings.from_env(
        {
            "AD_EMBEDDER": "siglip",
            "AD_SIGLIP_MODEL": "google/siglip-base-patch16-224",
            "AD_MILVUS_DIM": "512",
            "AD_IMAGE_ROOT": "/data/images",
        }
    )
    assert custom.siglip_model == "google/siglip-base-patch16-224"
    assert custom.embedding_dim == 512
    assert custom.image_root == "/data/images"
    with pytest.raises(ValueError):
        Settings.from_env({"AD_EMBEDDER": "clip"})


def test_settings_rejects_invalid_values() -> None:
    import pytest

    with pytest.raises(ValueError):
        Settings.from_env({"AD_MILVUS_DIM": "0"})
    with pytest.raises(ValueError):
        Settings.from_env({"AD_MILVUS_TOP_K": "-1"})