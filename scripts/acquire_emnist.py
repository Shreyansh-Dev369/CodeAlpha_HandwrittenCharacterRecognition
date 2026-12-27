"""Acquire official EMNIST ByClass files into data/raw/emnist/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from inkvision.config import ProjectConfig
from inkvision.data.acquisition import (
    EMNIST_ARCHIVE_MD5,
    EMNIST_ARCHIVE_URL,
    acquire_emnist_byclass,
)
from inkvision.data.validation import build_emnist_manifest, write_json_artifact
from inkvision.utils.logging import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download (resumable), verify checksum, and extract EMNIST ByClass files."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for raw EMNIST files (default: data/raw/emnist).",
    )
    parser.add_argument(
        "--url",
        default=EMNIST_ARCHIVE_URL,
        help="Source URL for the official EMNIST gzip.zip archive.",
    )
    parser.add_argument(
        "--expected-md5",
        default=EMNIST_ARCHIVE_MD5,
        help="Expected MD5 digest for archive verification.",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Retain gzip.zip after extracting the 5 EMNIST ByClass files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download and overwrite existing valid files.",
    )
    parser.add_argument(
        "--skip-manifest",
        action="store_true",
        help="Skip updating data/metadata/emnist_manifest.json after acquisition.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP socket timeout in seconds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging("INFO")
    logger = get_logger("scripts.acquire_emnist")

    config = ProjectConfig.default()
    output_dir = args.output_dir or (config.paths.data_raw / "emnist")

    result = acquire_emnist_byclass(
        output_dir,
        url=args.url,
        expected_md5=args.expected_md5,
        keep_archive=args.keep_archive,
        overwrite=args.overwrite,
        timeout=args.timeout,
    )

    if not args.skip_manifest:
        manifest_path = config.paths.data_metadata / "emnist_manifest.json"
        if manifest_path.is_file() and not result.downloaded_new_archive and not args.overwrite:
            logger.info("Existing manifest %s preserved (no new download).", manifest_path)
        else:
            manifest = build_emnist_manifest(output_dir, acquisition=result)
            write_json_artifact(manifest_path, manifest)
            logger.info("Wrote dataset manifest to %s.", manifest_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
