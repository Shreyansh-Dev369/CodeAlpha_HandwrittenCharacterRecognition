"""Smoke tests for package and planned subpackage imports."""

import importlib

import inkvision
from inkvision import exceptions


def test_package_metadata() -> None:
    assert inkvision.__version__ == "0.1.0"
    assert inkvision.PROJECT_NAME == "InkVision"


def test_subpackages_are_importable() -> None:
    modules = (
        "inkvision.config",
        "inkvision.exceptions",
        "inkvision.data",
        "inkvision.preprocessing",
        "inkvision.models",
        "inkvision.training",
        "inkvision.evaluation",
        "inkvision.inference",
        "inkvision.utils",
        "inkvision.utils.logging",
        "inkvision.utils.paths",
        "inkvision.utils.seed",
    )
    for module_name in modules:
        imported = importlib.import_module(module_name)
        assert imported is not None


def test_exception_hierarchy() -> None:
    assert issubclass(exceptions.ConfigurationError, exceptions.InkVisionError)
    assert issubclass(exceptions.PathResolutionError, exceptions.InkVisionError)
    assert issubclass(exceptions.DatasetNotReadyError, exceptions.InkVisionError)
    assert issubclass(exceptions.ArtifactError, exceptions.InkVisionError)
