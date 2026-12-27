"""Unit tests for IDX binary parsing, EMNIST mapping loading, and orientation transforms."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from inkvision.data.idx import (
    IDX_IMAGE_MAGIC,
    IDX_LABEL_MAGIC,
    build_class_mapping_records,
    iter_idx_image_chunks,
    parse_mapping_file,
    read_idx_labels,
)
from inkvision.data.orientation import orient_emnist_image
from inkvision.exceptions import DatasetValidationError


def _write_idx_images(
    path: Path,
    images: np.ndarray,
    *,
    magic: int = IDX_IMAGE_MAGIC,
    compress: bool = True,
    extra_bytes: bytes = b"",
    truncate_bytes: int = 0,
) -> Path:
    header = struct.pack(">IIII", magic, images.shape[0], images.shape[1], images.shape[2])
    payload = images.astype(np.uint8).tobytes()
    content = header + payload + extra_bytes
    if truncate_bytes > 0:
        content = content[:-truncate_bytes]
    if compress:
        with gzip.open(path, "wb") as gz:
            gz.write(content)
    else:
        path.write_bytes(content)
    return path


def _write_idx_labels(
    path: Path,
    labels: np.ndarray,
    *,
    magic: int = IDX_LABEL_MAGIC,
    compress: bool = True,
    extra_bytes: bytes = b"",
    truncate_bytes: int = 0,
) -> Path:
    header = struct.pack(">II", magic, labels.shape[0])
    content = header + labels.astype(np.uint8).tobytes() + extra_bytes
    if truncate_bytes > 0:
        content = content[:-truncate_bytes]
    if compress:
        with gzip.open(path, "wb") as gz:
            gz.write(content)
    else:
        path.write_bytes(content)
    return path


def test_iter_idx_image_chunks_parses_valid_gzip(tmp_path: Path) -> None:
    expected = np.arange(5 * 4 * 4, dtype=np.uint8).reshape(5, 4, 4)
    path = _write_idx_images(tmp_path / "imgs.idx3-ubyte.gz", expected)

    chunks = list(iter_idx_image_chunks(path, chunk_size=2))
    assert len(chunks) == 3
    header = chunks[0][0]
    assert (header.magic, header.count, header.rows, header.cols) == (IDX_IMAGE_MAGIC, 5, 4, 4)
    reconstructed = np.concatenate([batch for _, batch in chunks], axis=0)
    assert np.array_equal(reconstructed, expected)


def test_iter_idx_image_chunks_rejects_bad_magic(tmp_path: Path) -> None:
    images = np.zeros((2, 4, 4), dtype=np.uint8)
    path = _write_idx_images(tmp_path / "bad_magic.gz", images, magic=9999)
    with pytest.raises(DatasetValidationError, match="magic"):
        list(iter_idx_image_chunks(path))


def test_iter_idx_image_chunks_rejects_truncated_payload(tmp_path: Path) -> None:
    images = np.zeros((2, 4, 4), dtype=np.uint8)
    path = _write_idx_images(tmp_path / "trunc.gz", images, truncate_bytes=3)
    with pytest.raises(DatasetValidationError, match="Truncated"):
        list(iter_idx_image_chunks(path))


def test_iter_idx_image_chunks_rejects_trailing_bytes(tmp_path: Path) -> None:
    images = np.zeros((2, 4, 4), dtype=np.uint8)
    path = _write_idx_images(tmp_path / "extra.gz", images, extra_bytes=b"\x01")
    with pytest.raises(DatasetValidationError, match="trailing"):
        list(iter_idx_image_chunks(path))


def test_read_idx_labels_valid_and_invalid(tmp_path: Path) -> None:
    expected = np.array([0, 1, 61, 10], dtype=np.uint8)
    good = _write_idx_labels(tmp_path / "labels.gz", expected)
    header, parsed = read_idx_labels(good)
    assert header.count == 4
    assert np.array_equal(parsed, expected)

    bad_magic = _write_idx_labels(tmp_path / "bad.gz", expected, magic=2051)
    with pytest.raises(DatasetValidationError, match="magic"):
        read_idx_labels(bad_magic)

    truncated = _write_idx_labels(tmp_path / "trunc_l.gz", expected, truncate_bytes=1)
    with pytest.raises(DatasetValidationError, match="Truncated"):
        read_idx_labels(truncated)


def test_parse_mapping_file_and_records(tmp_path: Path) -> None:
    lines = [
        "0 48",  # '0'
        "1 65",  # 'A'
        "2 97",  # 'a'
    ]
    mapping_file = tmp_path / "mapping.txt"
    mapping_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    parsed = parse_mapping_file(mapping_file)
    assert parsed == {0: 48, 1: 65, 2: 97}

    records = build_class_mapping_records(parsed, expected_classes=3)
    assert [rec["character"] for rec in records] == ["0", "A", "a"]
    assert [rec["group"] for rec in records] == ["digit", "uppercase", "lowercase"]


def test_parse_mapping_file_rejects_gaps_and_duplicates(tmp_path: Path) -> None:
    gap = tmp_path / "gap.txt"
    gap.write_text("0 48\n2 49\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="contiguous"):
        parse_mapping_file(gap)

    dup = tmp_path / "dup.txt"
    dup.write_text("0 48\n1 48\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Duplicate character"):
        parse_mapping_file(dup)


def test_orient_emnist_image_2d_and_3d() -> None:
    raw = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    oriented = orient_emnist_image(raw)
    assert oriented.shape == (3, 2)
    assert oriented.flags["C_CONTIGUOUS"]
    assert np.array_equal(oriented, raw.T)

    batch = np.stack([raw, raw + 10], axis=0)
    oriented_batch = orient_emnist_image(batch)
    assert oriented_batch.shape == (2, 3, 2)
    assert np.array_equal(oriented_batch[1], (raw + 10).T)

    with pytest.raises(DatasetValidationError):
        orient_emnist_image(np.zeros((2, 2, 2, 2), dtype=np.uint8))
