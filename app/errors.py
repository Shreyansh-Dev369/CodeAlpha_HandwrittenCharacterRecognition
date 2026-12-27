"""Typed user-facing exceptions and safe message formatting for the InkVision UI."""

from __future__ import annotations

from inkvision.exceptions import ArtifactError, ConfigurationError, InkVisionError


class InputValidationError(ValueError):
    """Raised when a user drawing or uploaded image fails input validation."""


class UploadValidationError(InputValidationError):
    """Raised when an uploaded image has an invalid format, size, or payload."""


class CanvasDecodeError(InputValidationError):
    """Raised when a canvas data URL payload cannot be decoded into an image."""


class ModelUnavailableError(RuntimeError):
    """Raised when the finalized model artifact cannot be loaded for inference."""


def format_user_error(exc: Exception) -> str:
    """Convert internal exceptions into clear, non-leaky messages for the UI."""
    if isinstance(exc, InputValidationError):
        return str(exc)
    if isinstance(exc, ModelUnavailableError):
        return str(exc)
    if isinstance(exc, ArtifactError):
        return (
            "The finalized model artifact could not be verified or loaded. "
            "Confirm that `artifacts/models/cnn/best/` contains the intact checkpoint, "
            "metadata JSON, and calibration sidecar."
        )
    if isinstance(exc, ConfigurationError):
        return f"Invalid input or inference configuration: {exc}"
    if isinstance(exc, InkVisionError):
        return f"InkVision encountered a processing error: {exc}"
    return "An unexpected error occurred while processing this input. Please try again."
