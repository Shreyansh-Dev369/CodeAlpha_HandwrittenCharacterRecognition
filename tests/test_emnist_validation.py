"""Unit tests for streaming validation, overlap detection, manifest, and preview grids."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from inkvision.data.acquisition import BYCLASS_FILENAMES
from inkvision.data.idx import IDX_IMAGE_MAGIC, IDX_LABEL_MAGIC
from inkvision.data.validation import (
    build_emnist_manifest,
    generate_preview_grids,
    validate_emnist_byclass,
)
from inkvision.exceptions import DatasetValidationError


def _write_synthetic_split(
    directory: Path,
    prefix: str,
    images: np.ndarray,
    labels: np.ndarray,
) -> None:
    img_path = directory / f"emnist-byclass-{prefix}-images-idx3-ubyte.gz"
    lbl_path = directory / f"emnist-byclass-{prefix}-labels-idx1-ubyte.gz"
    with gzip.open(img_path, "wb") as gz:
        gz.write(struct.pack(">IIII", IDX_IMAGE_MAGIC, images.shape[0], 28, 28))
        gz.write(images.astype(np.uint8).tobytes())
    with gzip.open(lbl_path, "wb") as gz:
        gz.write(struct.pack(">II", IDX_LABEL_MAGIC, labels.shape[0]))
        gz.write(labels.astype(np.uint8).tobytes())


def _write_synthetic_mapping(directory: Path, chars: list[str]) -> None:
    lines = [f"{idx} {ord(ch)}" for idx, ch in enumerate(chars)]
    (directory / BYCLASS_FILENAMES["mapping"]).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_distinct_image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((28, 28), dtype=np.uint8)
    img[4:24, 4:24] = rng.integers(0, 256, size=(20, 20), dtype=np.uint8)
    return img


def test_validate_emnist_synthetic_overlap_and_manifest(tmp_path: Path) -> None:
    chars = [
        "0",
        "O",
        "o",
        "1",
        "I",
        "l",
        "5",
        "S",
        "s",
        "2",
        "Z",
        "z",
        "A",
        "B",
        "a",
        "b",
        "E",
        "F",
        "G",
        "R",
        "3",
        "4",
        "7",
        "g",
        "q",
    ]
    _write_synthetic_mapping(tmp_path, chars)

    shared_same = _make_distinct_image(100)
    shared_conflict = _make_distinct_image(101)
    blank = np.zeros((28, 28), dtype=np.uint8)

    train_imgs = np.stack(
        [*(_make_distinct_image(i) for i in range(len(chars))), shared_same, shared_conflict, blank]
    )
    train_labels = np.array([*range(len(chars)), 0, 1, 2], dtype=np.uint8)

    test_imgs = np.stack([_make_distinct_image(500), shared_same, shared_conflict])
    # shared_same has label 0 in both train & test; shared_conflict has label 1 vs 2.
    test_labels = np.array([3, 0, 2], dtype=np.uint8)

    _write_synthetic_split(tmp_path, "train", train_imgs, train_labels)
    _write_synthetic_split(tmp_path, "test", test_imgs, test_labels)

    report, records, samples = validate_emnist_byclass(
        tmp_path,
        expected_classes=len(chars),
        chunk_size=5,
    )

    assert report["integrity_passed"] is True
    assert report["totals"]["train_samples"] == len(chars) + 3
    assert report["totals"]["test_samples"] == 3
    assert report["partitions"]["train"]["blank_all_zero_images"] == 1
    assert report["cross_partition_overlap"] == {
        "unique_shared_image_hashes": 2,
        "test_records_matching_train_hash": 2,
        "test_records_same_label_match": 1,
        "test_records_conflicting_label_match": 1,
    }
    assert report["missing_classes"]["total"] == []

    manifest = build_emnist_manifest(tmp_path, validation_report=report)
    assert set(manifest["files"]) == set(BYCLASS_FILENAMES)
    for meta in manifest["files"].values():
        assert len(meta["sha256"]) == 64
        assert len(meta["md5"]) == 32

    previews = generate_preview_grids(samples, records, tmp_path / "previews", scale=2)
    assert previews["orientation_check"].is_file()
    assert previews["class_samples"].is_file()


def test_validate_emnist_detects_count_mismatch(tmp_path: Path) -> None:
    _write_synthetic_mapping(tmp_path, ["0", "A"])
    train_imgs = np.stack([_make_distinct_image(1), _make_distinct_image(2)])
    train_labels = np.array([0], dtype=np.uint8)  # mismatch!
    _write_synthetic_split(tmp_path, "train", train_imgs, train_labels)
    _write_synthetic_split(tmp_path, "test", train_imgs[:1], np.array([1], dtype=np.uint8))

    with pytest.raises(DatasetValidationError, match="count mismatch"):
        validate_emnist_byclass(tmp_path, expected_classes=2)


def test_validate_emnist_flags_out_of_range_label(tmp_path: Path) -> None:
    _write_synthetic_mapping(tmp_path, ["0", "A"])
    imgs = np.stack([_make_distinct_image(1), _make_distinct_image(2)])
    _write_synthetic_split(tmp_path, "train", imgs, np.array([0, 99], dtype=np.uint8))
    _write_synthetic_split(tmp_path, "test", imgs[:1], np.array([1], dtype=np.uint8))

    report, _, _ = validate_emnist_byclass(tmp_path, expected_classes=2)
    assert report["integrity_passed"] is False
    assert report["partitions"]["train"]["invalid_label_count"] == 1
