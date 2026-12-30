#!/usr/bin/env python3
"""Business acceptance test for the BDD100K multimodal retrieval workflow.

This is intentionally a business-level E2E check, not a unit test: it runs the
real CLI against real BDD100K val metadata/images and verifies the business
outcomes expected from retrieval, corner-case mining/reflow and auto-labeling.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(args: list[str], *, env: dict[str, str] | None = None) -> str:
    command = [sys.executable, "-m", "ad_milvus", *args]
    proc = subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({proc.returncode}): {' '.join(command)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _descending(values: list[float]) -> bool:
    return all(values[i] >= values[i + 1] for i in range(len(values) - 1))


def run_business_acceptance(
    labels_path: Path,
    image_dir: Path,
    output_dir: Path,
    *,
    siglip_model: str,
    images_limit: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_rows = sum(
        1 for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    _check(expected_rows >= 1000, f"expected full BDD100K val shard metadata, got {expected_rows} rows")

    started = time.time()
    report: dict[str, Any] = {
        "business_test": "bdd100k_multimodal_retrieval_acceptance",
        "input": {
            "labels": str(labels_path),
            "label_rows": expected_rows,
            "image_dir": str(image_dir),
            "images_limit": images_limit,
            "siglip_model": siglip_model,
        },
        "checks": {},
    }

    # 1) Business ingestion: full val shard labels -> canonical manifest via real CLI.
    full_manifest = output_dir / "bdd100k_val_scenarios.jsonl"
    convert_out = _run_cli(
        [
            "convert-bdd100k",
            "--labels",
            str(labels_path),
            "--split",
            "val",
            "--image-dir",
            "bdd100k/images/10k/val",
            "--output",
            str(full_manifest),
        ]
    )
    convert_payload = json.loads(convert_out)
    converted_rows = sum(
        1 for line in full_manifest.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    _check(convert_payload["converted"] == expected_rows, "convert count mismatch")
    _check(converted_rows == expected_rows, "manifest line count mismatch")
    report["checks"]["ingest_convert"] = {
        "passed": True,
        "converted": converted_rows,
        "manifest": str(full_manifest),
    }

    # 2) Business retrieval: "rainy night urban road + pedestrian" must return
    #    exactly matching business scenarios ranked by hybrid score.
    search_json = output_dir / "search_rainy_night_pedestrian.json"
    _run_cli(
        [
            "search",
            "--query",
            "雨夜城市道路行人",
            "--data",
            str(full_manifest),
            "--top-k",
            "5",
            "--json-output",
            str(search_json),
        ]
    )
    search_payload = json.loads(search_json.read_text(encoding="utf-8"))
    hits = search_payload["hits"]
    _check(len(hits) == 5, f"expected 5 search hits, got {len(hits)}")
    _check(
        all(
            hit["weather"] == "rainy"
            and hit["road_type"] == "urban"
            and hit["time_of_day"] == "night"
            and "pedestrian" in hit["tags"]
            for hit in hits
        ),
        "search hits violate parsed business filters",
    )
    scores = [float(hit["score"]) for hit in hits]
    _check(_descending(scores), f"search hits not sorted by score: {scores}")
    _check(scores[0] >= 0.5, f"top hybrid score too low: {scores[0]}")
    _check(
        "weather == \"rainy\"" in search_payload["milvus_filter"]
        and "road_type == \"urban\"" in search_payload["milvus_filter"]
        and "time_of_day == \"night\"" in search_payload["milvus_filter"]
        and "pedestrian" in search_payload["milvus_filter"],
        "Milvus filter expression missing expected constraints",
    )
    report["checks"]["retrieval_rainy_night_pedestrian"] = {
        "passed": True,
        "filter": search_payload["milvus_filter"],
        "keywords": search_payload["matched_keywords"],
        "top_hits": [
            {
                "rank": hit["rank"],
                "score": hit["score"],
                "clip_id": hit["clip_id"],
                "caption": hit["caption"],
            }
            for hit in hits[:3]
        ],
    }

    # 3) Business corner-case mining and data reflow export.
    reflow_path = output_dir / "bdd100k_reflow.jsonl"
    mine_out = _run_cli(
        [
            "mine",
            "--data",
            str(full_manifest),
            "--top-n",
            "10",
            "--output",
            str(reflow_path),
        ]
    )
    mine_payload = json.loads(mine_out)
    cases = mine_payload["cases"]
    _check(mine_payload["scanned_records"] == expected_rows, "mine scanned count mismatch")
    _check(mine_payload["returned"] == 10 and len(cases) == 10, "expected 10 mined cases")
    case_scores = [float(case["score"]) for case in cases]
    _check(_descending(case_scores), f"mined cases not sorted: {case_scores}")
    clip_ids = [case["clip_id"] for case in cases]
    _check(len(set(clip_ids)) == len(clip_ids), "mined cases must be deduplicated by clip")
    _check(any(float(case["risk_score"]) >= 0.6 for case in cases), "expected high-risk corner case in top 10")
    reflow_rows = [
        json.loads(line)
        for line in reflow_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    _check(len(reflow_rows) == 10, "reflow JSONL line count mismatch")
    _check(
        all(
            row["schema_version"] == "reflow.v1"
            and row["review_required"] is True
            and row["pseudo_labels"]["weather"]
            and row["reasons"]
            for row in reflow_rows
        ),
        "reflow rows missing business fields",
    )
    _check(
        [row["clip_id"] for row in reflow_rows] == clip_ids,
        "reflow order differs from mined cases",
    )
    _check(
        _descending([float(row["priority_score"]) for row in reflow_rows]),
        "reflow priorities not sorted descending",
    )
    report["checks"]["corner_case_mining_reflow"] = {
        "passed": True,
        "scanned_records": mine_payload["scanned_records"],
        "returned": len(cases),
        "top_cases": [
            {
                "clip_id": case["clip_id"],
                "score": case["score"],
                "risk_score": case["risk_score"],
                "caption": case["caption"],
                "reasons": case["reasons"],
            }
            for case in cases[:2]
        ],
    }

    # 4) Business auto-labeling on the full val manifest (offline HashingEmbedder).
    from ad_milvus.auto_label import AutoLabeler
    from ad_milvus.embedder import HashingEmbedder, SiglipEmbedder
    from ad_milvus.memory_store import InMemoryScenarioStore
    from ad_milvus.models import ScenarioRecord
    from ad_milvus.pipeline import ScenarioIndexer, ScenarioRetriever

    records = ScenarioRecord.from_jsonl(full_manifest)
    hashing_embedder = HashingEmbedder(64)
    memory_store = InMemoryScenarioStore()
    ScenarioIndexer(memory_store, hashing_embedder).index(records)
    labeler = AutoLabeler(ScenarioRetriever(memory_store, hashing_embedder), top_k=5)
    pseudo = labeler.suggest("雨天城市道路夜晚")
    _check(len(pseudo.neighbor_ids) == 5, "auto-label should use 5 neighbors")
    _check(pseudo.confidence >= 0.5, f"auto-label confidence too low: {pseudo.confidence}")
    _check(pseudo.weather == "rainy", f"auto-label weather mismatch: {pseudo.weather}")
    _check(pseudo.road_type == "urban", f"auto-label road_type mismatch: {pseudo.road_type}")
    _check(pseudo.time_of_day == "night", f"auto-label time_of_day mismatch: {pseudo.time_of_day}")
    report["checks"]["auto_label_offline"] = {
        "passed": True,
        "caption": pseudo.caption,
        "tags": list(pseudo.tags),
        "weather": pseudo.weather,
        "road_type": pseudo.road_type,
        "time_of_day": pseudo.time_of_day,
        "confidence": pseudo.confidence,
        "neighbor_ids": list(pseudo.neighbor_ids),
    }

    # 5) Business multimodal retrieval with real BDD100K JPGs + SigLIP 2.
    image_files = sorted(image_dir.glob("*.jpg"))
    _check(len(image_files) >= images_limit, f"expected {images_limit} images, found {len(image_files)}")
    siglip_manifest = output_dir / "bdd100k_val_siglip_subset.jsonl"
    convert_siglip = json.loads(
        _run_cli(
            [
                "convert-bdd100k",
                "--labels",
                str(labels_path),
                "--split",
                "val",
                "--image-dir",
                str(image_dir),
                "--limit",
                str(images_limit),
                "--output",
                str(siglip_manifest),
            ]
        )
    )
    _check(convert_siglip["converted"] == images_limit, "SigLIP subset convert count mismatch")
    subset_records = ScenarioRecord.from_jsonl(siglip_manifest)
    _check(len(subset_records) == images_limit, "SigLIP subset record count mismatch")
    for record in subset_records:
        _check(Path(record.image_uri).is_file(), f"missing local image for {record.image_uri}")

    siglip_embedder = SiglipEmbedder(
        model_name=siglip_model,
        dim=768,
        image_root=str(image_dir),
    )
    siglip_store = InMemoryScenarioStore()
    ScenarioIndexer(siglip_store, siglip_embedder).index(subset_records)
    _check(siglip_store.count() == images_limit, "SigLIP store count mismatch")
    siglip_retriever = ScenarioRetriever(siglip_store, siglip_embedder)
    siglip_result = siglip_retriever.search("城市道路车辆", top_k=5)
    _check(len(siglip_result.hits) == 5, "SigLIP hybrid search should return 5 hits")
    _check(
        all(hit.record.road_type == "urban" for hit in siglip_result.hits),
        "SigLIP hybrid hits violate urban filter",
    )
    siglip_scores = [float(hit.score) for hit in siglip_result.hits]
    _check(_descending(siglip_scores), f"SigLIP hits not sorted: {siglip_scores}")
    _check(siglip_scores[0] >= 0.3, f"SigLIP top score too low: {siglip_scores[0]}")
    _check(
        any("car" in hit.record.tags for hit in siglip_result.hits),
        "SigLIP top hits should include vehicle scenarios",
    )
    image_result = siglip_retriever.search("城市道路车辆", top_k=5, mode="image")
    _check(len(image_result.hits) == 5, "SigLIP image-only search should return 5 hits")
    _check(
        all(hit.record.road_type == "urban" for hit in image_result.hits),
        "SigLIP image-only hits violate urban filter",
    )
    probe = siglip_embedder.encode_scene(subset_records[0])
    _check(len(probe) == 768, f"unexpected SigLIP embedding dim: {len(probe)}")
    _check(abs(sum(value * value for value in probe) - 1.0) < 1e-3, "SigLIP vector not L2 normalized")

    siglip_labels = AutoLabeler(siglip_retriever, top_k=5).suggest("城市道路白天")
    _check(len(siglip_labels.neighbor_ids) == 5, "SigLIP auto-label should use 5 neighbors")
    _check(siglip_labels.confidence > 0.0, "SigLIP auto-label confidence must be positive")
    _check(siglip_labels.road_type == "urban", "SigLIP auto-label road_type should be urban")
    report["checks"]["siglip_real_image_retrieval"] = {
        "passed": True,
        "indexed_images": siglip_store.count(),
        "embedding_dim": len(probe),
        "hybrid_query": "城市道路车辆",
        "hybrid_top_hits": [
            {
                "rank": rank,
                "score": round(float(hit.score), 6),
                "clip_id": hit.record.clip_id,
                "caption": hit.record.caption,
                "image_uri": hit.record.image_uri,
            }
            for rank, hit in enumerate(siglip_result.hits, start=1)
        ],
        "image_only_top_score": round(float(image_result.hits[0].score), 6),
        "auto_label": {
            "confidence": siglip_labels.confidence,
            "tags": list(siglip_labels.tags),
            "road_type": siglip_labels.road_type,
        },
    }

    report["status"] = "passed"
    report["duration_seconds"] = round(time.time() - started, 2)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="BDD100K val metadata.jsonl path")
    parser.add_argument("--image-dir", required=True, help="directory with downloaded BDD100K JPGs")
    parser.add_argument("--output-dir", required=True, help="directory for acceptance report/artifacts")
    parser.add_argument(
        "--siglip-model",
        default=os.environ.get("AD_SIGLIP_MODEL", "google/siglip2-base-patch16-224"),
    )
    parser.add_argument("--images-limit", type=int, default=48)
    args = parser.parse_args()

    try:
        report = run_business_acceptance(
            Path(args.labels),
            Path(args.image_dir),
            Path(args.output_dir),
            siglip_model=args.siglip_model,
            images_limit=args.images_limit,
        )
    except Exception as exc:  # noqa: BLE001
        failure = {
            "business_test": "bdd100k_multimodal_retrieval_acceptance",
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "business_report.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(failure, ensure_ascii=False, indent=2))
        return 1

    report_path = Path(args.output_dir) / "business_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())