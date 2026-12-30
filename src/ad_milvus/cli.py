"""Command-line interface for the autonomous-driving multimodal retrieval demo."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .bdd100k import convert_bdd100k
from .config import Settings, configure_logging
from .embedder import create_embedder
from .errors import AdMilvusError
from .memory_store import InMemoryScenarioStore
from .milvus_store import MilvusScenarioStore, MilvusStoreConfig
from .mining import CornerCaseMiner
from .models import ScenarioRecord
from .pipeline import ScenarioIndexer, ScenarioRetriever

logger = logging.getLogger(__name__)


def _add_milvus_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--uri", default=None, help="override AD_MILVUS_URI")
    parser.add_argument("--collection", default=None, help="override AD_MILVUS_COLLECTION")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ad-milvus",
        description="Milvus-powered multimodal scenario retrieval for autonomous driving.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("version", help="print package version")

    search = subparsers.add_parser("search", help="semantic + structured scenario search")
    search.add_argument("--query", required=True, help="natural-language scenario description")
    search.add_argument("--top-k", type=int, default=None)
    search.add_argument("--mode", choices=["hybrid", "text", "image"], default=None)
    search.add_argument("--data", default=None, help="JSONL manifest; runs fully in memory without Milvus")
    search.add_argument("--json-output", default=None, help="optional path to write JSON result")
    _add_milvus_options(search)

    mine = subparsers.add_parser("mine", help="mine rare / risky corner cases and export reflow manifest")
    mine.add_argument("--top-n", type=int, default=10)
    mine.add_argument("--min-risk", type=float, default=0.0)
    mine.add_argument("--data", default=None, help="JSONL manifest; runs fully in memory without Milvus")
    mine.add_argument("--output", default=None, help="optional reflow JSONL output path")
    _add_milvus_options(mine)

    ingest = subparsers.add_parser("ingest", help="encode a JSONL manifest into Milvus")
    ingest.add_argument("--data", required=True, help="JSONL manifest to ingest")
    ingest.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="override AD_INGEST_BATCH_SIZE for streaming batches",
    )
    _add_milvus_options(ingest)

    convert = subparsers.add_parser(
        "convert-bdd100k",
        help="convert BDD100K label JSON/JSONL/directory into the canonical ScenarioRecord JSONL manifest",
    )
    convert.add_argument(
        "--labels",
        required=True,
        help="path to BDD100K label JSON array, per-image JSON/dir, or HF metadata.jsonl",
    )
    convert.add_argument("--output", required=True, help="output JSONL manifest path")
    convert.add_argument("--split", choices=["train", "val", "test"], default="val")
    convert.add_argument(
        "--image-dir",
        default=None,
        help="image URI directory prefix (default: bdd100k/images/10k/<split>)",
    )
    convert.add_argument("--limit", type=int, default=None, help="optional max entries for quick runs")
    return parser


def _milvus_config(args: argparse.Namespace, settings: Settings) -> MilvusStoreConfig:
    return MilvusStoreConfig(
        uri=args.uri or settings.milvus_uri,
        token=settings.milvus_token,
        collection_name=args.collection or settings.collection_name,
        dim=settings.embedding_dim,
        max_retries=settings.milvus_max_retries,
        retry_backoff_seconds=settings.milvus_retry_backoff_seconds,
    )


def _build_embedder(settings: Settings):
    return create_embedder(
        settings.embedder,
        dim=settings.embedding_dim,
        model_name=settings.effective_embedder_model,
        image_root=settings.image_root or None,
    )


def _build_store(args: argparse.Namespace, settings: Settings):
    embedder = _build_embedder(settings)
    data_path = getattr(args, "data", None)
    if data_path:
        store = InMemoryScenarioStore()
        indexer = ScenarioIndexer(
            store,
            embedder,
            batch_size=settings.ingest_batch_size,
        )
        indexer.index(ScenarioRecord.iter_jsonl(data_path))
        return store, embedder
    return MilvusScenarioStore(_milvus_config(args, settings)), embedder


def _cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    store, embedder = _build_store(args, settings)
    retriever = ScenarioRetriever(store, embedder)
    result = retriever.search(
        args.query,
        top_k=args.top_k or settings.default_top_k,
        mode=args.mode or settings.search_mode,
    )
    payload = {
        "query": args.query,
        "matched_keywords": list(result.parsed.matched_keywords),
        "milvus_filter": result.parsed.filters.to_expr(),
        "hits": [
            {
                "rank": rank,
                "record_id": hit.record_id,
                "clip_id": hit.record.clip_id,
                "frame_ts": hit.record.frame_ts,
                "score": round(hit.score, 6),
                "caption": hit.record.caption,
                "weather": hit.record.weather,
                "road_type": hit.record.road_type,
                "time_of_day": hit.record.time_of_day,
                "tags": list(hit.record.tags),
                "image_uri": hit.record.image_uri,
            }
            for rank, hit in enumerate(result.hits, start=1)
        ],
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.json_output:
        Path(args.json_output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _cmd_mine(args: argparse.Namespace, settings: Settings) -> int:
    store, _ = _build_store(args, settings)
    miner = CornerCaseMiner(store)
    cases = miner.mine(top_n=args.top_n, min_risk_score=args.min_risk)
    written = 0
    if args.output:
        written = miner.export_reflow(cases, args.output)
    payload = {
        "scanned_records": store.count(),
        "returned": len(cases),
        "reflow_output": args.output,
        "reflow_written": written,
        "cases": [
            {
                "record_id": case.record.record_id,
                "clip_id": case.record.clip_id,
                "frame_ts": case.record.frame_ts,
                "score": case.score,
                "caption": case.record.caption,
                "weather": case.record.weather,
                "road_type": case.record.road_type,
                "time_of_day": case.record.time_of_day,
                "risk_score": case.record.risk_score,
                "tags": list(case.record.tags),
                "reasons": list(case.reasons),
            }
            for case in cases
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_convert_bdd100k(args: argparse.Namespace) -> int:
    image_dir = args.image_dir or f"bdd100k/images/10k/{args.split}"
    count = convert_bdd100k(
        args.labels,
        args.output,
        image_dir=image_dir,
        limit=args.limit,
    )
    payload = {
        "converted": count,
        "labels": args.labels,
        "output": args.output,
        "image_dir": image_dir,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    embedder = _build_embedder(settings)
    batch_size = args.batch_size if args.batch_size is not None else settings.ingest_batch_size
    if batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer")
    store = MilvusScenarioStore(_milvus_config(args, settings))
    indexer = ScenarioIndexer(store, embedder, batch_size=batch_size)
    count = indexer.index(ScenarioRecord.iter_jsonl(args.data))
    payload = {
        "ingested": count,
        "collection": store.collection_name,
        "uri": store.config.uri,
        "embedder": settings.embedder,
        "batch_size": batch_size,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "version":
            print(f"ad-milvus {__version__}")
            return 0
        if args.command == "convert-bdd100k":
            return _cmd_convert_bdd100k(args)
        settings = Settings.from_env()
        configure_logging(settings.log_level)
        logger.debug("running command=%s embedder=%s", args.command, settings.embedder)
        if args.command == "search":
            return _cmd_search(args, settings)
        if args.command == "mine":
            return _cmd_mine(args, settings)
        if args.command == "ingest":
            return _cmd_ingest(args, settings)
        parser.error(f"unknown command: {args.command}")
        return 2
    except (AdMilvusError, ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())