"""Scaffold sanity checks: interpreter version and package importability."""

import importlib
import sys

import pytest


def test_python_version() -> None:
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize(
    "module",
    [
        "src",
        "src.envs",
        "src.algorithms",
        "src.algorithms.original",
        "src.algorithms.extension",
        "experiments",
    ],
)
def test_packages_importable(module: str) -> None:
    importlib.import_module(module)
