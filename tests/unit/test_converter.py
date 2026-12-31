"""Tests for the shared subprocess converter boundary."""

import sys

import pytest

from cta import _converter


def test_success_preserves_captured_stdout() -> None:
    result = _converter.run(
        [sys.executable, "-c", "print('converted')"],
        tool="test converter",
        timeout=10,
    )
    assert result.stdout == "converted\n"
    assert result.returncode == 0


def test_error_keeps_tail_of_stderr_without_entire_log() -> None:
    with pytest.raises(RuntimeError, match="exit status 4") as raised:
        _converter.run(
            [
                sys.executable,
                "-c",
                "import sys; print('old' + 'x' * 4096 + 'last error', "
                "file=sys.stderr); sys.exit(4)",
            ],
            tool="test converter",
            timeout=10,
        )
    message = str(raised.value)
    assert message.endswith("last error")
    assert "old" not in message
    assert len(message) < 2200


def test_error_without_stderr_still_names_tool_and_exit_status() -> None:
    with pytest.raises(
        RuntimeError, match="test converter failed with exit status 4"
    ):
        _converter.run(
            [sys.executable, "-c", "raise SystemExit(4)"],
            tool="test converter",
            timeout=10,
        )
