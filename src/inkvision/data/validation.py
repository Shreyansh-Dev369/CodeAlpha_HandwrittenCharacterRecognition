"""Streaming validation, manifest generation, and visual preview grids for EMNIST ByClass."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inkvision.data.acquisition import (
    BYCLASS_FILENAMES,
    EMNIST_ARCHIVE_MD5,
    EMNIST_ARCHIVE_URL,
    EMNIST_OFFICIAL_PAGE,
    AcquisitionResult,
    compute_file_hashes,
)
from inkvision.data.idx import (
    build_class_mapping_records,
    iter_idx_image_chunks,
    parse_mapping_file,
    read_idx_labels,
)
from inkvision.data.orientation import describe_orientation_transform, orient_emnist_image
from inkvision.exceptions import DatasetValidationError
from inkvision.utils.logging import get_logger

logger = get_logger("data.validation")

_DIGEST_SIZE = 16  # 128-bit BLAKE2b digests: ~13 MB for 814k images, negligible collision risk.
_DIGEST_DTYPE = np.dtype(f"S{_DIGEST_SIZE}")
_DEFAULT_AMBIGUOUS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("0", "O", "o"),
    ("1", "I", "l"),
    ("5", "S", "s"),
    ("2", "Z", "z"),
)


def _hash_image_batch(images: np.ndarray) -> np.ndarray:
    digests = np.empty(images.shape[0], dtype=_DIGEST_DTYPE)
    for idx in range(images.shape[0]):
        digests[idx] = hashlib.blake2b(images[idx].tobytes(), digest_size=_DIGEST_SIZE).digest()
    return digests


def _count_duplicates_sorted(sorted_hashes: np.ndarray) -> tuple[int, int]:
    """Return ``(unique_count, extra_duplicate_records)`` from a sorted hash array."""
    total = int(sorted_hashes.shape[0])
    if total == 0:
        return 0, 0
    unique_count = 1 + int(np.count_nonzero(sorted_hashes[1:] != sorted_hashes[:-1]))
    return unique_count, total - unique_count


def _scan_split(
    images_path: Path,
    labels_path: Path,
    *,
    num_classes: int,
    chunk_size: int = 8192,
    sample_targets: dict[int, int] | None = None,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Stream-validate one partition (train or test) using bounded memory."""
    label_header, labels = read_idx_labels(labels_path)

    invalid_mask = labels >= num_classes
    invalid_label_count = int(np.count_nonzero(invalid_mask))

    class_counts = np.zeros(num_classes, dtype=np.int64)
    if invalid_label_count == 0:
        class_counts += np.bincount(labels, minlength=num_classes)
    else:
        valid_labels = labels[~invalid_mask]
        class_counts += np.bincount(valid_labels, minlength=num_classes)

    digest_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    collected_samples: dict[int, np.ndarray] = {}
    targets = sample_targets or {}

    total_images = 0
    pixel_min = 255
    pixel_max = 0
    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    pixel_total_count = 0
    blank_count = 0
    saturated_count = 0
    rows = 0
    cols = 0

    cursor = 0
    for header, chunk in iter_idx_image_chunks(images_path, chunk_size=chunk_size):
        if total_images == 0:
            rows, cols = header.rows, header.cols
            if header.count != label_header.count:
                raise DatasetValidationError(
                    f"Image/label count mismatch between {images_path.name} ({header.count}) "
                    f"and {labels_path.name} ({label_header.count})."
                )

        batch_len = int(chunk.shape[0])
        batch_labels = labels[cursor : cursor + batch_len]
        total_images += batch_len

        chunk_min = int(chunk.min())
        chunk_max = int(chunk.max())
        pixel_min = min(pixel_min, chunk_min)
        pixel_max = max(pixel_max, chunk_max)

        chunk_f64 = chunk.astype(np.float64)
        pixel_sum += float(chunk_f64.sum())
        pixel_sq_sum += float(np.square(chunk_f64).sum())
        pixel_total_count += int(chunk.size)

        flat_max = chunk.reshape(batch_len, -1).max(axis=1)
        flat_min = chunk.reshape(batch_len, -1).min(axis=1)
        blank_count += int(np.count_nonzero(flat_max == 0))
        saturated_count += int(np.count_nonzero(flat_min == 255))

        digest_chunks.append(_hash_image_batch(chunk))
        label_chunks.append(batch_labels.copy())

        if targets and len(collected_samples) < len(targets):
            for class_idx in targets:
                if class_idx in collected_samples:
                    continue
                matches = np.flatnonzero(batch_labels == class_idx)
                if matches.size > 0:
                    collected_samples[class_idx] = chunk[int(matches[0])].copy()

        cursor += batch_len

    if total_images != label_header.count:
        raise DatasetValidationError(
            f"Streamed image count ({total_images}) != label count ({label_header.count})."
        )

    all_hashes = (
        np.concatenate(digest_chunks) if digest_chunks else np.empty(0, dtype=_DIGEST_DTYPE)
    )
    all_labels = np.concatenate(label_chunks) if label_chunks else np.empty(0, dtype=np.uint8)

    order = np.argsort(all_hashes, kind="mergesort")
    sorted_hashes = all_hashes[order]
    sorted_labels = all_labels[order]
    unique_images, dup_records = _count_duplicates_sorted(sorted_hashes)

    mean = pixel_sum / pixel_total_count if pixel_total_count else 0.0
    variance = (pixel_sq_sum / pixel_total_count) - (mean * mean) if pixel_total_count else 0.0
    std = math.sqrt(max(0.0, variance))

    summary: dict[str, object] = {
        "image_count": total_images,
        "label_count": int(label_header.count),
        "image_shape": [rows, cols],
        "dtype": "uint8",
        "pixel_min": pixel_min if total_images else None,
        "pixel_max": pixel_max if total_images else None,
        "pixel_mean_uint8": round(mean, 4),
        "pixel_std_uint8": round(std, 4),
        "pixel_mean_unit": round(mean / 255.0, 6),
        "pixel_std_unit": round(std / 255.0, 6),
        "invalid_label_count": invalid_label_count,
        "blank_all_zero_images": blank_count,
        "saturated_all_255_images": saturated_count,
        "unique_image_hashes": unique_images,
        "within_split_duplicate_records": dup_records,
        "class_counts": [int(c) for c in class_counts],
    }
    return summary, sorted_hashes, sorted_labels, collected_samples


def _cross_partition_duplicates(
    train_hashes: np.ndarray,
    train_labels: np.ndarray,
    test_hashes: np.ndarray,
    test_labels: np.ndarray,
) -> dict[str, int]:
    """Count exact BLAKE2b image-hash overlaps between official train and test sets."""
    if train_hashes.size == 0 or test_hashes.size == 0:
        return {
            "unique_shared_image_hashes": 0,
            "test_records_matching_train_hash": 0,
            "test_records_same_label_match": 0,
            "test_records_conflicting_label_match": 0,
        }

    # Build lookup index ranges in sorted train hashes using searchsorted.
    left = np.searchsorted(train_hashes, test_hashes, side="left")
    right = np.searchsorted(train_hashes, test_hashes, side="right")
    has_match = right > left
    matched_test_indices = np.flatnonzero(has_match)

    same_label_matches = 0
    conflict_label_matches = 0
    shared_hashes: set[bytes] = set()

    for idx in matched_test_indices:
        h = bytes(test_hashes[idx])
        shared_hashes.add(h)
        t_label = int(test_labels[idx])
        train_slice_labels = train_labels[int(left[idx]) : int(right[idx])]
        if np.any(train_slice_labels == t_label):
            same_label_matches += 1
        else:
            conflict_label_matches += 1

    return {
        "unique_shared_image_hashes": len(shared_hashes),
        "test_records_matching_train_hash": int(matched_test_indices.size),
        "test_records_same_label_match": same_label_matches,
        "test_records_conflicting_label_match": conflict_label_matches,
    }


def _group_totals(
    records: list[dict[str, object]],
    counts: list[int],
) -> dict[str, int]:
    totals = {"digit": 0, "uppercase": 0, "lowercase": 0}
    for rec, count in zip(records, counts, strict=True):
        totals[str(rec["group"])] += count
    return totals


def _imbalance_summary(
    records: list[dict[str, object]],
    counts: list[int],
) -> dict[str, object]:
    pairs = list(zip(records, counts, strict=True))
    min_rec, min_count = min(pairs, key=lambda item: item[1])
    max_rec, max_count = max(pairs, key=lambda item: item[1])
    ratio = round(max_count / min_count, 2) if min_count > 0 else None
    return {
        "min_class": {
            "class_index": min_rec["class_index"],
            "character": min_rec["character"],
            "count": min_count,
        },
        "max_class": {
            "class_index": max_rec["class_index"],
            "character": max_rec["character"],
            "count": max_count,
        },
        "max_to_min_ratio": ratio,
    }


def validate_emnist_byclass(
    data_dir: Path,
    *,
    expected_classes: int = 62,
    chunk_size: int = 8192,
) -> tuple[dict[str, object], list[dict[str, object]], dict[int, np.ndarray]]:
    """Run full integrity, class-distribution, and cross-partition validation.

    Returns:
        ``(validation_report, class_mapping_records, raw_sample_images_by_class)``
    """
    resolved_dir = Path(data_dir)
    paths = {key: resolved_dir / name for key, name in BYCLASS_FILENAMES.items()}
    for key, path in paths.items():
        if not path.is_file():
            raise DatasetValidationError(f"Missing required EMNIST file ({key}): {path}")

    index_to_codepoint = parse_mapping_file(paths["mapping"])
    records = build_class_mapping_records(index_to_codepoint, expected_classes=expected_classes)
    sample_targets = {int(rec["class_index"]): 1 for rec in records}

    logger.info("Validating EMNIST ByClass train partition...")
    train_summary, train_hashes, train_labels, train_samples = _scan_split(
        paths["train_images"],
        paths["train_labels"],
        num_classes=expected_classes,
        chunk_size=chunk_size,
        sample_targets=sample_targets,
    )

    logger.info("Validating EMNIST ByClass test partition...")
    test_summary, test_hashes, test_labels, _ = _scan_split(
        paths["test_images"],
        paths["test_labels"],
        num_classes=expected_classes,
        chunk_size=chunk_size,
    )

    logger.info("Checking exact cross-partition image hashes (train vs. test)...")
    overlap = _cross_partition_duplicates(train_hashes, train_labels, test_hashes, test_labels)

    train_counts: list[int] = train_summary.pop("class_counts")  # type: ignore[assignment]
    test_counts: list[int] = test_summary.pop("class_counts")  # type: ignore[assignment]
    total_counts = [tr + te for tr, te in zip(train_counts, test_counts, strict=True)]

    missing_train = [i for i, c in enumerate(train_counts) if c == 0]
    missing_test = [i for i, c in enumerate(test_counts) if c == 0]
    missing_total = [i for i, c in enumerate(total_counts) if c == 0]

    per_class: list[dict[str, object]] = []
    train_total = int(train_summary["image_count"])  # type: ignore[arg-type]
    test_total = int(test_summary["image_count"])  # type: ignore[arg-type]
    grand_total = train_total + test_total

    for rec, tr_c, te_c, tot_c in zip(
        records, train_counts, test_counts, total_counts, strict=True
    ):
        per_class.append(
            {
                "class_index": rec["class_index"],
                "ascii_code": rec["ascii_code"],
                "character": rec["character"],
                "group": rec["group"],
                "train_count": tr_c,
                "test_count": te_c,
                "total_count": tot_c,
                "train_share": round(tr_c / train_total, 6) if train_total else 0.0,
                "test_share": round(te_c / test_total, 6) if test_total else 0.0,
                "train_ratio_of_class": round(tr_c / tot_c, 4) if tot_c else 0.0,
            }
        )

    integrity_passed = (
        train_summary["invalid_label_count"] == 0
        and test_summary["invalid_label_count"] == 0
        and not missing_total
        and train_summary["image_shape"] == [28, 28]
        and test_summary["image_shape"] == [28, 28]
    )

    report: dict[str, object] = {
        "dataset": "emnist-byclass",
        "validated_at_utc": datetime.now(UTC).isoformat(),
        "num_classes": expected_classes,
        "integrity_passed": integrity_passed,
        "official_splits_preserved": True,
        "hash_algorithm": "blake2b-128bit (raw uint8 pixels)",
        "orientation": describe_orientation_transform(),
        "totals": {
            "train_samples": train_total,
            "test_samples": test_total,
            "total_samples": grand_total,
            "train_fraction": round(train_total / grand_total, 4) if grand_total else 0.0,
            "test_fraction": round(test_total / grand_total, 4) if grand_total else 0.0,
        },
        "partitions": {
            "train": train_summary,
            "test": test_summary,
        },
        "cross_partition_overlap": overlap,
        "missing_classes": {
            "train": missing_train,
            "test": missing_test,
            "total": missing_total,
        },
        "group_totals": {
            "train": _group_totals(records, train_counts),
            "test": _group_totals(records, test_counts),
            "total": _group_totals(records, total_counts),
        },
        "imbalance": {
            "train": _imbalance_summary(records, train_counts),
            "test": _imbalance_summary(records, test_counts),
            "total": _imbalance_summary(records, total_counts),
        },
        "class_distribution": per_class,
    }
    return report, records, train_samples


def build_emnist_manifest(
    data_dir: Path,
    *,
    acquisition: AcquisitionResult | None = None,
    validation_report: dict[str, object] | None = None,
) -> dict[str, object]:
    """Generate a reproducible file-level manifest with local SHA-256 and MD5 checksums."""
    resolved_dir = Path(data_dir)
    files_manifest: dict[str, dict[str, object]] = {}
    for key, filename in BYCLASS_FILENAMES.items():
        path = resolved_dir / filename
        if not path.is_file():
            raise DatasetValidationError(f"Cannot build manifest; missing file: {path}")
        hashes = compute_file_hashes(path, ("sha256", "md5"))
        files_manifest[key] = {
            "filename": filename,
            "size_bytes": path.stat().st_size,
            "sha256": hashes["sha256"],
            "md5": hashes["md5"],
        }

    manifest: dict[str, object] = {
        "dataset": "emnist-byclass",
        "official_page": EMNIST_OFFICIAL_PAGE,
        "source_archive_url": acquisition.source_url if acquisition else EMNIST_ARCHIVE_URL,
        "reference_archive_md5_torchvision": EMNIST_ARCHIVE_MD5,
        "reference_md5_note": (
            "NIST does not publish a separate checksum manifest on the EMNIST landing page; "
            "MD5 is cross-checked against torchvision.datasets.EMNIST.md5."
        ),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "downloaded_at_utc": acquisition.acquired_at_utc if acquisition else None,
        "archive_last_modified": acquisition.archive_last_modified if acquisition else None,
        "archive_etag": acquisition.archive_etag if acquisition else None,
        "archive_size_bytes": acquisition.archive_size_bytes if acquisition else None,
        "archive_hashes": acquisition.archive_hashes if acquisition else None,
        "archive_retained": acquisition.archive_retained if acquisition else False,
        "orientation": describe_orientation_transform(),
        "files": files_manifest,
    }
    if validation_report is not None:
        manifest["totals"] = validation_report.get("totals")
        manifest["integrity_passed"] = validation_report.get("integrity_passed")
    return manifest


def write_json_artifact(path: Path, payload: object) -> Path:
    """Write formatted UTF-8 JSON to disk, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return target


def _load_mono_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("DejaVuSansMono.ttf", "consola.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_preview_grids(
    raw_samples: dict[int, np.ndarray],
    class_records: list[dict[str, object]],
    output_dir: Path,
    *,
    scale: int = 3,
) -> dict[str, Path]:
    """Render Pillow inspection grids verifying EMNIST orientation and class labels.

    Produces:
        - ``emnist_orientation_check.png``: RAW vs. transposed (upright) comparison.
        - ``emnist_class_samples.png``: representative grid across all 62 classes
          plus highlighted ambiguous pairs (0/O/o, 1/I/l, 5/S/s, 2/Z/z).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bg = (14, 15, 17)
    plate = (27, 30, 36)
    rule = (61, 68, 82)
    fg = (242, 239, 233)
    muted = (160, 156, 148)
    accent = (224, 163, 58)

    char_to_rec = {str(rec["character"]): rec for rec in class_records}
    tile = 28 * scale
    label_font = _load_mono_font(12)
    title_font = _load_mono_font(15)

    # 1. Orientation comparison: RAW vs. transposed (upright)
    orientation_chars = ["2", "3", "4", "5", "7", "A", "B", "E", "F", "G", "R", "a", "b", "g", "q"]
    cols = len(orientation_chars)
    pad = 12
    header_h = 56
    label_h = 22
    cell_w = tile + pad
    width = pad + cols * cell_w + 110
    height = header_h + 2 * (tile + label_h + pad) + 20

    ori_img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(ori_img)
    draw.text(
        (pad, 14), "EMNIST ByClass Orientation Check — RAW vs. transpose", fill=fg, font=title_font
    )
    draw.text(
        (pad, 34),
        "Top: raw IDX uint8 order  |  Bottom: orient_emnist_image (np.swapaxes(-2, -1))",
        fill=muted,
        font=label_font,
    )

    row_specs = [
        ("RAW IDX", False),
        ("TRANSPOSE", True),
    ]
    for row_idx, (row_label, apply_transform) in enumerate(row_specs):
        y0 = header_h + row_idx * (tile + label_h + pad)
        draw.text(
            (pad, y0 + tile // 2 - 6),
            row_label,
            fill=accent if apply_transform else muted,
            font=label_font,
        )
        for col_idx, ch in enumerate(orientation_chars):
            rec = char_to_rec[ch]
            class_idx = int(rec["class_index"])
            raw = raw_samples[class_idx]
            arr = orient_emnist_image(raw) if apply_transform else raw
            x0 = 110 + col_idx * cell_w
            tile_img = Image.fromarray(arr, mode="L").resize((tile, tile), Image.Resampling.NEAREST)
            draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], fill=plate, outline=rule)
            ori_img.paste(tile_img.convert("RGB"), (x0, y0))
            draw.text((x0 + 4, y0 + tile + 4), f"{ch} ({class_idx})", fill=fg, font=label_font)

    ori_path = out_dir / "emnist_orientation_check.png"
    ori_img.save(ori_path)

    # 2. All 62 classes + ambiguous pairs row
    grid_cols = 13
    grid_rows = math.ceil(len(class_records) / grid_cols)
    cell_h = tile + label_h + 10
    grid_w = pad + grid_cols * cell_w
    ambig_section_h = tile + label_h + 52
    grid_h = header_h + grid_rows * cell_h + ambig_section_h + pad

    samples_img = Image.new("RGB", (grid_w, grid_h), bg)
    sdraw = ImageDraw.Draw(samples_img)
    sdraw.text(
        (pad, 14),
        "EMNIST ByClass Representative Samples (All 62 Classes, Oriented Upright)",
        fill=fg,
        font=title_font,
    )
    sdraw.text(
        (pad, 34),
        "One raw training sample per official class index (00-61) after np.swapaxes(-2, -1)",
        fill=muted,
        font=label_font,
    )

    for pos, rec in enumerate(class_records):
        r = pos // grid_cols
        c = pos % grid_cols
        class_idx = int(rec["class_index"])
        ch = str(rec["character"])
        grp = str(rec["group"])[0].upper()  # D / U / L
        x0 = pad + c * cell_w
        y0 = header_h + r * cell_h
        arr = orient_emnist_image(raw_samples[class_idx])
        tile_img = Image.fromarray(arr, mode="L").resize((tile, tile), Image.Resampling.NEAREST)
        sdraw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], fill=plate, outline=rule)
        samples_img.paste(tile_img.convert("RGB"), (x0, y0))
        sdraw.text(
            (x0 + 2, y0 + tile + 3), f"{class_idx:02d}:{ch} [{grp}]", fill=fg, font=label_font
        )

    # Ambiguous pairs strip at bottom
    ay_header = header_h + grid_rows * cell_h + 14
    sdraw.line([(pad, ay_header - 6), (grid_w - pad, ay_header - 6)], fill=rule, width=1)
    sdraw.text(
        (pad, ay_header),
        "Visually Ambiguous Pairs (0/O/o, 1/I/l, 5/S/s, 2/Z/z)",
        fill=accent,
        font=label_font,
    )
    ay = ay_header + 22
    ax = pad
    for group in _DEFAULT_AMBIGUOUS_GROUPS:
        for ch in group:
            rec = char_to_rec[ch]
            class_idx = int(rec["class_index"])
            grp = str(rec["group"])[0].upper()
            arr = orient_emnist_image(raw_samples[class_idx])
            tile_img = Image.fromarray(arr, mode="L").resize((tile, tile), Image.Resampling.NEAREST)
            sdraw.rectangle([ax - 1, ay - 1, ax + tile, ay + tile], fill=plate, outline=accent)
            samples_img.paste(tile_img.convert("RGB"), (ax, ay))
            sdraw.text((ax + 2, ay + tile + 3), f"{ch} [{grp}]", fill=accent, font=label_font)
            ax += cell_w
        ax += 18  # extra gap separating groups

    samples_path = out_dir / "emnist_class_samples.png"
    samples_img.save(samples_path)

    return {
        "orientation_check": ori_path,
        "class_samples": samples_path,
    }
