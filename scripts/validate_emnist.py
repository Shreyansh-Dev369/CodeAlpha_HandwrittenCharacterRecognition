"""Validate acquired EMNIST ByClass files, generate metadata, and render preview grids."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from inkvision.config import ProjectConfig
from inkvision.data.validation import (
    build_emnist_manifest,
    generate_preview_grids,
    validate_emnist_byclass,
    write_json_artifact,
)
from inkvision.utils.logging import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream-validate EMNIST ByClass files and generate metadata and previews."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing extracted EMNIST ByClass files (default: data/raw/emnist).",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=None,
        help="Destination directory for JSON metadata outputs (default: data/metadata).",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Destination directory for preview PNG grids (default: artifacts/diagnostics).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=8192,
        help="Number of images decoded per streaming batch.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging("INFO")
    logger = get_logger("scripts.validate_emnist")

    config = ProjectConfig.default()
    data_dir = args.data_dir or (config.paths.data_raw / "emnist")
    metadata_dir = args.metadata_dir or config.paths.data_metadata
    preview_dir = args.preview_dir or (config.paths.artifacts / "diagnostics")

    report, class_records, sample_images = validate_emnist_byclass(
        data_dir,
        expected_classes=config.dataset.num_classes,
        chunk_size=args.chunk_size,
    )

    mapping_path = write_json_artifact(
        metadata_dir / "class_mapping.json",
        {
            "dataset": "emnist-byclass",
            "num_classes": len(class_records),
            "source_file": "emnist-byclass-mapping.txt",
            "classes": class_records,
        },
    )
    report_path = write_json_artifact(metadata_dir / "dataset_validation_report.json", report)

    manifest_path = metadata_dir / "emnist_manifest.json"
    existing_manifest: dict[str, object] = {}
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    refreshed_manifest = build_emnist_manifest(data_dir, validation_report=report)
    for key in (
        "downloaded_at_utc",
        "archive_last_modified",
        "archive_etag",
        "archive_size_bytes",
        "archive_hashes",
        "archive_retained",
    ):
        if existing_manifest.get(key) is not None:
            refreshed_manifest[key] = existing_manifest[key]
    write_json_artifact(manifest_path, refreshed_manifest)

    previews = generate_preview_grids(sample_images, class_records, preview_dir)
    logger.info("Wrote class mapping to %s.", mapping_path)
    logger.info("Wrote validation report to %s.", report_path)
    logger.info("Updated manifest at %s.", manifest_path)
    for name, path in previews.items():
        logger.info("Rendered preview (%s) to %s.", name, path)

    totals = report["totals"]
    logger.info("Totals: %s | integrity_passed=%s", totals, report["integrity_passed"])
    return 0 if report["integrity_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
