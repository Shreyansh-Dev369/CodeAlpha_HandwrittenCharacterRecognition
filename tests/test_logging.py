"""Tests for logging configuration helpers."""

from pathlib import Path

import pytest

from inkvision.exceptions import ConfigurationError
from inkvision.utils.logging import configure_logging, get_logger


def test_configure_logging_is_idempotent(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "inkvision.log"
    logger = configure_logging("DEBUG", log_file=log_file)
    initial_count = len(logger.handlers)

    logger_again = configure_logging("INFO", log_file=log_file)
    assert logger_again is logger
    assert len(logger_again.handlers) == initial_count
    assert log_file.is_file()

    # Clean up temporary file handler to avoid cross-test leakage.
    for handler in list(logger.handlers):
        if getattr(handler, "baseFilename", None):
            handler.close()
            logger.removeHandler(handler)


def test_get_logger_namespaces_under_inkvision() -> None:
    assert get_logger("inkvision").name == "inkvision"
    assert get_logger("inkvision.data").name == "inkvision.data"
    assert get_logger("training").name == "inkvision.training"


def test_configure_logging_rejects_invalid_level() -> None:
    with pytest.raises(ConfigurationError):
        configure_logging("INVALID")
    with pytest.raises(ConfigurationError):
        configure_logging(True)  # type: ignore[arg-type]
