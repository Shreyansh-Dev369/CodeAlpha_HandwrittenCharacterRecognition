"""Domain-specific exception hierarchy for InkVision."""


class InkVisionError(Exception):
    """Base exception for all InkVision errors."""


class ConfigurationError(InkVisionError):
    """Raised when project or experiment configuration values are invalid."""


class PathResolutionError(InkVisionError):
    """Raised when repository or project paths cannot be resolved safely."""


class DatasetNotReadyError(InkVisionError):
    """Raised when an operation requires dataset files that are not yet available."""


class ArtifactError(InkVisionError):
    """Raised when saving, locating, or validating model artifacts fails."""
