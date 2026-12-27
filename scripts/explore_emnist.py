"""Build/reuse the oriented EMNIST memmap cache and run streaming data exploration."""

from __future__ import annotations

import argparse
import sys
import time

from inkvision.config import ProjectConfig
from inkvision.data.acquisition import BYCLASS_FILENAMES
from inkvision.preprocessing.dataset import load_memmap_split, prepare_memmap_cache
from inkvision.preprocessing.exploration import run_data_exploration, write_exploration_summary
from inkvision.utils.logging import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cache oriented EMNIST uint8 arrays (memmap) and run data exploration."
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=8192,
        help="Streaming batch size for cache generation and statistics.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Force regeneration of data/interim/emnist oriented memmap arrays.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging("INFO")
    logger = get_logger("scripts.explore_emnist")

    config = ProjectConfig.default()
    raw_dir = config.paths.data_raw / "emnist"
    cache_dir = config.paths.data_interim / "emnist"
    charts_dir = config.paths.artifacts / "diagnostics" / "exploration"
    summary_path = config.paths.data_metadata / "exploration_summary.json"

    t0 = time.perf_counter()
    cache_paths = prepare_memmap_cache(
        raw_dir,
        cache_dir,
        chunk_size=args.chunk_size,
        overwrite=args.rebuild_cache,
    )
    t_cache = time.perf_counter() - t0
    logger.info("Memmap cache ready in %.2fs.", t_cache)

    train_images, train_labels = load_memmap_split(cache_dir, "train")
    test_images, test_labels = load_memmap_split(cache_dir, "test")

    t1 = time.perf_counter()
    summary = run_data_exploration(
        train_images,
        train_labels,
        test_images,
        test_labels,
        raw_dir / BYCLASS_FILENAMES["mapping"],
        charts_dir,
        chunk_size=args.chunk_size,
    )
    t_exp = time.perf_counter() - t1

    summary["timing_seconds"] = {
        "memmap_cache": round(t_cache, 2),
        "exploration_and_charts": round(t_exp, 2),
    }
    summary["cache_files"] = {
        key: {"filename": path.name, "size_bytes": path.stat().st_size}
        for key, path in cache_paths.items()
    }
    write_exploration_summary(summary_path, summary)
    logger.info(
        "Exploration complete in %.2fs (peak Python heap: %.2f MB). Summary: %s",
        t_exp,
        summary["peak_python_heap_mb"],
        summary_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
