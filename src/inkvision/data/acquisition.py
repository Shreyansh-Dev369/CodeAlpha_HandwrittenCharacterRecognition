"""Reproducible, resumable EMNIST ByClass acquisition and archive extraction."""

from __future__ import annotations

import hashlib
import shutil
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from inkvision.exceptions import DatasetDownloadError, DatasetValidationError
from inkvision.utils.logging import get_logger

logger = get_logger("data.acquisition")

EMNIST_OFFICIAL_PAGE = "https://www.nist.gov/itl/products-and-services/emnist-dataset"
EMNIST_ARCHIVE_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
EMNIST_ARCHIVE_FILENAME = "gzip.zip"
# Published MD5 reference from torchvision.datasets.EMNIST (NIST does not publish a manifest).
EMNIST_ARCHIVE_MD5 = "58c8d27c78d21e728a6bc7b3cc06412e"

BYCLASS_FILENAMES: dict[str, str] = {
    "train_images": "emnist-byclass-train-images-idx3-ubyte.gz",
    "train_labels": "emnist-byclass-train-labels-idx1-ubyte.gz",
    "test_images": "emnist-byclass-test-images-idx3-ubyte.gz",
    "test_labels": "emnist-byclass-test-labels-idx1-ubyte.gz",
    "mapping": "emnist-byclass-mapping.txt",
}

BYCLASS_MEMBERS: tuple[str, ...] = tuple(f"gzip/{name}" for name in BYCLASS_FILENAMES.values())

_HASH_CHUNK_BYTES = 1024 * 1024
_USER_AGENT = "InkVision/0.1 (EMNIST ByClass dataset acquisition)"


@dataclass(frozen=True)
class AcquisitionResult:
    """Metadata returned after acquiring or reusing EMNIST ByClass files."""

    output_dir: Path
    source_url: str
    downloaded_new_archive: bool
    archive_retained: bool
    archive_size_bytes: int | None
    archive_hashes: dict[str, str] | None
    archive_last_modified: str | None
    archive_etag: str | None
    files: dict[str, Path]
    acquired_at_utc: str


def compute_file_hashes(
    path: Path,
    algorithms: tuple[str, ...] = ("sha256", "md5"),
) -> dict[str, str]:
    """Compute one or more cryptographic digests for a file using streaming reads."""
    resolved = Path(path)
    if not resolved.is_file():
        raise DatasetValidationError(f"Cannot hash missing file: {resolved}")

    hashers = {algo.lower(): hashlib.new(algo.lower()) for algo in algorithms}
    with resolved.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            for hasher in hashers.values():
                hasher.update(chunk)
    return {name: hasher.hexdigest() for name, hasher in hashers.items()}


def verify_checksum(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_md5: str | None = None,
) -> dict[str, str]:
    """Compute SHA-256 and MD5 hashes and validate any supplied expected digests."""
    hashes = compute_file_hashes(path, ("sha256", "md5"))
    if expected_sha256 is not None and hashes["sha256"].lower() != expected_sha256.lower():
        raise DatasetValidationError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {hashes['sha256']}."
        )
    if expected_md5 is not None and hashes["md5"].lower() != expected_md5.lower():
        raise DatasetValidationError(
            f"MD5 mismatch for {path}: expected {expected_md5}, got {hashes['md5']}."
        )
    return hashes


def _parse_total_from_content_range(header_value: str | None) -> int | None:
    if not header_value or "/" not in header_value:
        return None
    total_str = header_value.rsplit("/", 1)[-1].strip()
    if total_str == "*" or not total_str.isdigit():
        return None
    return int(total_str)


def download_with_resume(
    url: str,
    destination: Path,
    *,
    chunk_size: int = _HASH_CHUNK_BYTES,
    timeout: float = 60.0,
) -> dict[str, object]:
    """Download ``url`` to ``destination`` with HTTP Range resume support.

    Writes incrementally to ``<destination>.part`` and atomically replaces
    ``destination`` only after byte length matches the server response header.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.part")

    existing_bytes = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": _USER_AGENT}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        logger.info("Resuming download for %s from byte %d.", dest.name, existing_bytes)
    else:
        logger.info("Downloading %s from %s.", dest.name, url)

    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            last_modified = response.headers.get("Last-Modified")
            etag = response.headers.get("ETag")
            content_length_raw = response.headers.get("Content-Length")
            content_length = (
                int(content_length_raw)
                if content_length_raw and content_length_raw.isdigit()
                else None
            )

            if status == 206 and existing_bytes > 0:
                mode = "ab"
                expected_total = _parse_total_from_content_range(
                    response.headers.get("Content-Range")
                )
                if expected_total is None and content_length is not None:
                    expected_total = existing_bytes + content_length
                written = existing_bytes
            else:
                if existing_bytes > 0:
                    logger.info("Server ignored Range header; restarting download cleanly.")
                mode = "wb"
                expected_total = content_length
                written = 0

            with part.open(mode) as out_file:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    written += len(chunk)
    except urllib.error.HTTPError as exc:
        raise DatasetDownloadError(
            f"HTTP {exc.code} while downloading {url}: {exc.reason}."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DatasetDownloadError(f"Network error while downloading {url}: {exc}") from exc

    if expected_total is not None and written != expected_total:
        raise DatasetDownloadError(
            f"Incomplete download for {dest.name}: expected {expected_total} bytes, got {written}."
        )

    part.replace(dest)
    logger.info("Completed download of %s (%d bytes).", dest.name, written)
    return {
        "size_bytes": written,
        "last_modified": last_modified,
        "etag": etag,
    }


def extract_byclass_files(
    archive_path: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Extract only the 5 EMNIST ByClass files from the official ``gzip.zip`` archive."""
    resolved_archive = Path(archive_path)
    resolved_output = Path(output_dir)
    resolved_output.mkdir(parents=True, exist_ok=True)

    extracted: dict[str, Path] = {}
    try:
        with zipfile.ZipFile(resolved_archive, "r") as zf:
            available = set(zf.namelist())
            missing = [member for member in BYCLASS_MEMBERS if member not in available]
            if missing:
                raise DatasetValidationError(
                    f"Archive {resolved_archive} is missing expected ByClass entries: {missing}."
                )

            for key, filename in BYCLASS_FILENAMES.items():
                member = f"gzip/{filename}"
                target = (resolved_output / filename).resolve()
                if target.parent != resolved_output.resolve():
                    raise DatasetValidationError(f"Unsafe archive extraction target: {target}")

                if target.is_file() and not overwrite:
                    if target.stat().st_size == 0:
                        raise DatasetValidationError(
                            f"Existing file is empty (corrupt): {target}. Re-run with overwrite."
                        )
                    extracted[key] = target
                    continue

                tmp_target = target.with_name(f"{target.name}.tmp")
                with zf.open(member, "r") as src, tmp_target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=_HASH_CHUNK_BYTES)
                if tmp_target.stat().st_size == 0:
                    tmp_target.unlink(missing_ok=True)
                    raise DatasetValidationError(f"Extracted empty file from archive: {member}")
                tmp_target.replace(target)
                extracted[key] = target
    except zipfile.BadZipFile as exc:
        raise DatasetValidationError(f"Corrupted ZIP archive {resolved_archive}: {exc}") from exc

    return extracted


def _all_byclass_files_present(output_dir: Path) -> bool:
    return all(
        (output_dir / filename).is_file() and (output_dir / filename).stat().st_size > 0
        for filename in BYCLASS_FILENAMES.values()
    )


def acquire_emnist_byclass(
    output_dir: Path,
    *,
    url: str = EMNIST_ARCHIVE_URL,
    expected_md5: str | None = EMNIST_ARCHIVE_MD5,
    expected_sha256: str | None = None,
    keep_archive: bool = False,
    overwrite: bool = False,
    timeout: float = 60.0,
) -> AcquisitionResult:
    """Acquire EMNIST ByClass files into ``output_dir`` without redundant downloads.

    When all 5 ByClass files already exist and ``overwrite`` is False, they are
    reused directly without contacting the network.
    """
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_path = target_dir / EMNIST_ARCHIVE_FILENAME
    acquired_at = datetime.now(UTC).isoformat()

    if _all_byclass_files_present(target_dir) and not overwrite:
        logger.info("All 5 EMNIST ByClass files already present in %s; reusing.", target_dir)
        files = {key: target_dir / name for key, name in BYCLASS_FILENAMES.items()}
        archive_exists = archive_path.is_file()
        return AcquisitionResult(
            output_dir=target_dir,
            source_url=url,
            downloaded_new_archive=False,
            archive_retained=archive_exists,
            archive_size_bytes=archive_path.stat().st_size if archive_exists else None,
            archive_hashes=(
                compute_file_hashes(archive_path, ("sha256", "md5")) if archive_exists else None
            ),
            archive_last_modified=None,
            archive_etag=None,
            files=files,
            acquired_at_utc=acquired_at,
        )

    downloaded_new = False
    last_modified: str | None = None
    etag: str | None = None

    if not archive_path.is_file() or overwrite:
        meta = download_with_resume(url, archive_path, timeout=timeout)
        downloaded_new = True
        last_modified = meta["last_modified"] if isinstance(meta["last_modified"], str) else None
        etag = meta["etag"] if isinstance(meta["etag"], str) else None
    else:
        logger.info("Reusing existing archive %s.", archive_path)

    archive_size = archive_path.stat().st_size
    logger.info("Verifying checksum for %s (%d bytes).", archive_path.name, archive_size)
    archive_hashes = verify_checksum(
        archive_path,
        expected_sha256=expected_sha256,
        expected_md5=expected_md5,
    )
    logger.info(
        "Checksum verified: md5=%s sha256=%s",
        archive_hashes["md5"],
        archive_hashes["sha256"],
    )

    files = extract_byclass_files(archive_path, target_dir, overwrite=overwrite)
    logger.info("Extracted %d EMNIST ByClass files into %s.", len(files), target_dir)

    archive_retained = True
    if not keep_archive:
        archive_path.unlink(missing_ok=True)
        archive_retained = False
        logger.info("Removed temporary archive %s to avoid duplicate storage.", archive_path.name)

    return AcquisitionResult(
        output_dir=target_dir,
        source_url=url,
        downloaded_new_archive=downloaded_new,
        archive_retained=archive_retained,
        archive_size_bytes=archive_size,
        archive_hashes=archive_hashes,
        archive_last_modified=last_modified,
        archive_etag=etag,
        files=files,
        acquired_at_utc=acquired_at,
    )
