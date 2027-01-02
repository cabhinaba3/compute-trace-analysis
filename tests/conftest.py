"""Fixtures for the whole test suite."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_log_settings_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keeps a developer's settings from changing what the tests print."""
    for name in ("CTA_LOG", "PYTHONWARNINGS"):
        monkeypatch.delenv(name, raising=False)
