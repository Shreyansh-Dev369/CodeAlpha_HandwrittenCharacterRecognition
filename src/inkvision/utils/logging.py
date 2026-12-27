"""Consistent logging configuration for InkVision."""

from __future__ import annotations

import logging
from pathlib import Path

from inkvision.exceptions import ConfigurationError

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_BASE_LOGGER_NAME = "inkvision"


def _resolve_level(level: str | int) -> int:
    if isinstance(level, bool):
        raise ConfigurationError("Log level cannot be a boolean.")
    if isinstance(level, int):
        return level
    normalized = level.strip().upper()
    mapping = logging.getLevelNamesMapping()
    if normalized not in mapping:
        raise ConfigurationError(f"Unsupported log level: {level!r}.")
    return mapping[normalized]


def configure_logging(
    level: str | int = "INFO",
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure and return the base ``inkvision`` logger idempotently.

    Repeated calls update the log level without duplicating stream handlers.
    """
    resolved_level = _resolve_level(level)
    logger = logging.getLogger(_BASE_LOGGER_NAME)
    logger.setLevel(resolved_level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    has_stream_handler = any(
        isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )
    if not has_stream_handler:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        target_path = Path(log_file).expanduser().resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        has_file_handler = any(
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == target_path
            for handler in logger.handlers
        )
        if not has_file_handler:
            file_handler = logging.FileHandler(target_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def get_logger(name: str = _BASE_LOGGER_NAME) -> logging.Logger:
    """Return a namespaced logger under ``inkvision``."""
    if name == _BASE_LOGGER_NAME or name.startswith(f"{_BASE_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_BASE_LOGGER_NAME}.{name}")
