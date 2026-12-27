"""Streaming IDX binary parser and official EMNIST mapping loader."""

from __future__ import annotations

import gzip
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from inkvision.exceptions import DatasetValidationError

IDX_IMAGE_MAGIC = 2051  # 0x00000803: unsigned byte, 3D (images, rows, cols)
IDX_LABEL_MAGIC = 2049  # 0x00000801: unsigned byte, 1D (labels)
_IMAGE_HEADER_STRUCT = struct.Struct(">IIII")
_LABEL_HEADER_STRUCT = struct.Struct(">II")


@dataclass(frozen=True)
class IdxImageHeader:
    """Header fields parsed from an IDX3 uint8 image file."""

    magic: int
    count: int
    rows: int
    cols: int

    @property
    def image_bytes(self) -> int:
        return self.rows * self.cols

    @property
    def expected_payload_bytes(self) -> int:
        return self.count * self.image_bytes


@dataclass(frozen=True)
class IdxLabelHeader:
    """Header fields parsed from an IDX1 uint8 label file."""

    magic: int
    count: int


def open_idx_stream(path: Path) -> BinaryIO:
    """Open a raw or gzip-compressed IDX binary file for sequential reading."""
    resolved = Path(path)
    if not resolved.is_file():
        raise DatasetValidationError(f"IDX file does not exist: {resolved}")
    if resolved.suffix == ".gz":
        return gzip.open(resolved, "rb")  # type: ignore[return-value]
    return resolved.open("rb")


def _read_exact(stream: BinaryIO, size: int, *, context: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise DatasetValidationError(
            f"Truncated IDX {context}: expected {size} bytes, got {len(data)}."
        )
    return data


def read_idx_image_header(stream: BinaryIO) -> IdxImageHeader:
    """Parse and validate an IDX3 uint8 image header."""
    raw = _read_exact(stream, _IMAGE_HEADER_STRUCT.size, context="image header")
    magic, count, rows, cols = _IMAGE_HEADER_STRUCT.unpack(raw)
    if magic != IDX_IMAGE_MAGIC:
        raise DatasetValidationError(
            f"Invalid IDX image magic number: expected {IDX_IMAGE_MAGIC}, got {magic}."
        )
    if count < 0 or rows <= 0 or cols <= 0:
        raise DatasetValidationError(
            f"Invalid IDX image dimensions: count={count}, rows={rows}, cols={cols}."
        )
    return IdxImageHeader(magic=magic, count=count, rows=rows, cols=cols)


def read_idx_label_header(stream: BinaryIO) -> IdxLabelHeader:
    """Parse and validate an IDX1 uint8 label header."""
    raw = _read_exact(stream, _LABEL_HEADER_STRUCT.size, context="label header")
    magic, count = _LABEL_HEADER_STRUCT.unpack(raw)
    if magic != IDX_LABEL_MAGIC:
        raise DatasetValidationError(
            f"Invalid IDX label magic number: expected {IDX_LABEL_MAGIC}, got {magic}."
        )
    if count < 0:
        raise DatasetValidationError(f"Invalid IDX label count: {count}.")
    return IdxLabelHeader(magic=magic, count=count)


def inspect_idx_image_header(path: Path) -> IdxImageHeader:
    """Open an IDX image file and return its validated header without reading pixels."""
    try:
        with open_idx_stream(path) as stream:
            return read_idx_image_header(stream)
    except (OSError, EOFError) as exc:
        raise DatasetValidationError(f"Failed to read IDX image header from {path}: {exc}") from exc


def inspect_idx_label_header(path: Path) -> IdxLabelHeader:
    """Open an IDX label file and return its validated header without reading labels."""
    try:
        with open_idx_stream(path) as stream:
            return read_idx_label_header(stream)
    except (OSError, EOFError) as exc:
        raise DatasetValidationError(f"Failed to read IDX label header from {path}: {exc}") from exc


def iter_idx_image_chunks(
    path: Path,
    *,
    chunk_size: int = 8192,
) -> Iterator[tuple[IdxImageHeader, np.ndarray]]:
    """Stream IDX3 uint8 images in bounded memory chunks with strict size checks.

    Raises:
        DatasetValidationError: On bad magic numbers, corruption, truncation,
            or unexpected trailing bytes.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    try:
        with open_idx_stream(path) as stream:
            header = read_idx_image_header(stream)
            remaining = header.count
            while remaining > 0:
                batch = min(chunk_size, remaining)
                expected_bytes = batch * header.image_bytes
                raw = _read_exact(
                    stream,
                    expected_bytes,
                    context=f"image payload in {Path(path).name}",
                )
                images = np.frombuffer(raw, dtype=np.uint8).reshape(batch, header.rows, header.cols)
                remaining -= batch
                yield header, images

            trailing = stream.read(1)
            if trailing:
                raise DatasetValidationError(
                    f"Unexpected trailing bytes found after {header.count} images in {path}."
                )
    except (OSError, EOFError) as exc:
        raise DatasetValidationError(f"Corrupted IDX image file {path}: {exc}") from exc


def read_idx_labels(path: Path) -> tuple[IdxLabelHeader, np.ndarray]:
    """Read and validate an entire IDX1 uint8 label file (~700 KB for EMNIST train)."""
    try:
        with open_idx_stream(path) as stream:
            header = read_idx_label_header(stream)
            raw = _read_exact(
                stream,
                header.count,
                context=f"label payload in {Path(path).name}",
            )
            trailing = stream.read(1)
            if trailing:
                raise DatasetValidationError(
                    f"Unexpected trailing bytes found after {header.count} labels in {path}."
                )
            labels = np.frombuffer(raw, dtype=np.uint8).copy()
            return header, labels
    except (OSError, EOFError) as exc:
        raise DatasetValidationError(f"Corrupted IDX label file {path}: {exc}") from exc


def classify_character_group(char: str) -> str:
    """Classify a single ASCII alphanumeric glyph into digit, uppercase, or lowercase."""
    if len(char) != 1:
        raise DatasetValidationError(f"Expected a single character, got {char!r}.")
    if "0" <= char <= "9":
        return "digit"
    if "A" <= char <= "Z":
        return "uppercase"
    if "a" <= char <= "z":
        return "lowercase"
    raise DatasetValidationError(f"Unexpected non-alphanumeric character: {char!r}.")


def parse_mapping_file(path: Path) -> dict[int, int]:
    """Parse an official EMNIST ``*-mapping.txt`` file into ``{class_index: codepoint}``."""
    resolved = Path(path)
    if not resolved.is_file():
        raise DatasetValidationError(f"Mapping file does not exist: {resolved}")

    mapping: dict[int, int] = {}
    lines = resolved.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise DatasetValidationError(
                f"Malformed mapping entry at line {line_no} in {resolved}: {raw_line!r}."
            )
        try:
            class_idx = int(parts[0])
            codepoint = int(parts[1])
        except ValueError as exc:
            raise DatasetValidationError(
                f"Non-integer mapping entry at line {line_no} in {resolved}: {raw_line!r}."
            ) from exc

        if class_idx in mapping:
            raise DatasetValidationError(f"Duplicate class index {class_idx} in {resolved}.")
        if not (0 <= codepoint <= 127):
            raise DatasetValidationError(
                f"Non-ASCII codepoint {codepoint} for class {class_idx} in {resolved}."
            )
        mapping[class_idx] = codepoint

    if not mapping:
        raise DatasetValidationError(f"Mapping file is empty: {resolved}")

    expected_indices = list(range(len(mapping)))
    if sorted(mapping) != expected_indices:
        raise DatasetValidationError(
            f"Class indices in {resolved} must be contiguous from 0 to {len(mapping) - 1}."
        )
    if len(set(mapping.values())) != len(mapping):
        raise DatasetValidationError(f"Duplicate character codepoints found in {resolved}.")

    return dict(sorted(mapping.items()))


def build_class_mapping_records(
    index_to_codepoint: dict[int, int],
    *,
    expected_classes: int = 62,
) -> list[dict[str, object]]:
    """Build structured mapping records from parsed official EMNIST mapping indices."""
    if len(index_to_codepoint) != expected_classes:
        raise DatasetValidationError(
            f"Expected {expected_classes} classes, found {len(index_to_codepoint)}."
        )

    records: list[dict[str, object]] = []
    for class_idx in sorted(index_to_codepoint):
        codepoint = index_to_codepoint[class_idx]
        char = chr(codepoint)
        records.append(
            {
                "class_index": class_idx,
                "ascii_code": codepoint,
                "character": char,
                "group": classify_character_group(char),
            }
        )
    return records
