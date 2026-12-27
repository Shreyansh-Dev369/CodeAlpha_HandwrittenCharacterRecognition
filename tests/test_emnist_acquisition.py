"""Unit tests for EMNIST acquisition, checksum verification, and selective extraction."""

from __future__ import annotations

import hashlib
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest

from inkvision.data.acquisition import (
    BYCLASS_FILENAMES,
    acquire_emnist_byclass,
    compute_file_hashes,
    download_with_resume,
    extract_byclass_files,
    verify_checksum,
)
from inkvision.exceptions import DatasetValidationError


def _create_fake_emnist_zip(path: Path, *, include_extra: bool = True, omit: str = "") -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for filename in BYCLASS_FILENAMES.values():
            if filename == omit:
                continue
            zf.writestr(f"gzip/{filename}", f"content-of-{filename}".encode())
        if include_extra:
            zf.writestr("gzip/emnist-balanced-train-images-idx3-ubyte.gz", b"ignored-split")
    return path


def test_checksum_computation_and_mismatch(tmp_path: Path) -> None:
    target = tmp_path / "sample.bin"
    payload = b"inkvision-emnist-checksum-test"
    target.write_bytes(payload)

    expected_sha256 = hashlib.sha256(payload).hexdigest()
    expected_md5 = hashlib.md5(payload).hexdigest()

    hashes = compute_file_hashes(target)
    assert hashes == {"sha256": expected_sha256, "md5": expected_md5}
    assert verify_checksum(target, expected_sha256=expected_sha256, expected_md5=expected_md5)

    with pytest.raises(DatasetValidationError, match="MD5 mismatch"):
        verify_checksum(target, expected_md5="0" * 32)
    with pytest.raises(DatasetValidationError, match="SHA-256 mismatch"):
        verify_checksum(target, expected_sha256="f" * 64)


def test_extract_byclass_files_only_extracts_byclass(tmp_path: Path) -> None:
    archive = _create_fake_emnist_zip(tmp_path / "gzip.zip", include_extra=True)
    out = tmp_path / "extracted"
    extracted = extract_byclass_files(archive, out)

    assert set(extracted) == set(BYCLASS_FILENAMES)
    assert sorted(p.name for p in out.iterdir()) == sorted(BYCLASS_FILENAMES.values())
    assert not (out / "emnist-balanced-train-images-idx3-ubyte.gz").exists()


def test_extract_byclass_files_rejects_missing_member(tmp_path: Path) -> None:
    archive = _create_fake_emnist_zip(
        tmp_path / "incomplete.zip",
        omit=BYCLASS_FILENAMES["mapping"],
    )
    with pytest.raises(DatasetValidationError, match="missing expected ByClass entries"):
        extract_byclass_files(archive, tmp_path / "out")


def test_acquire_emnist_reuses_existing_files_without_network(tmp_path: Path) -> None:
    out = tmp_path / "emnist"
    out.mkdir()
    for filename in BYCLASS_FILENAMES.values():
        (out / filename).write_bytes(b"already-present")

    with patch("inkvision.data.acquisition.download_with_resume") as mock_dl:
        result = acquire_emnist_byclass(out)
        mock_dl.assert_not_called()

    assert result.downloaded_new_archive is False
    assert set(result.files) == set(BYCLASS_FILENAMES)


class _FakeResponse:
    def __init__(self, body: bytes, status: int, headers: dict[str, str]) -> None:
        self._buf = BytesIO(body)
        self.status = status
        self.headers = headers

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_download_with_resume_uses_http_range(tmp_path: Path) -> None:
    full_payload = b"0123456789ABCDEF"
    dest = tmp_path / "gzip.zip"
    part = tmp_path / "gzip.zip.part"
    part.write_bytes(full_payload[:6])

    captured_headers: dict[str, str] = {}

    def fake_urlopen(request: object, timeout: float = 60.0) -> _FakeResponse:
        headers = getattr(request, "headers", {})
        captured_headers.update(headers)
        return _FakeResponse(
            full_payload[6:],
            status=206,
            headers={
                "Content-Range": f"bytes 6-15/{len(full_payload)}",
                "Content-Length": str(len(full_payload) - 6),
                "ETag": '"test-etag"',
            },
        )

    with patch("inkvision.data.acquisition.urllib.request.urlopen", side_effect=fake_urlopen):
        meta = download_with_resume("https://example.test/gzip.zip", dest, chunk_size=4)

    assert captured_headers.get("Range") == "bytes=6-"
    assert dest.read_bytes() == full_payload
    assert not part.exists()
    assert meta["size_bytes"] == len(full_payload)
    assert meta["etag"] == '"test-etag"'
