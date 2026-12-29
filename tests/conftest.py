"""Global pytest configuration enforcing zero local GPU usage (CUDA_VISIBLE_DEVICES='')."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest


@pytest.fixture(autouse=True)
def _verify_cpu_isolation() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
