"""Runs external trace converters with user-facing errors."""

from collections.abc import Sequence
import subprocess

_STDERR_LIMIT = 2048


def run(
    command: Sequence[str], *, tool: str, timeout: float
) -> subprocess.CompletedProcess[str]:
    """Runs a converter and retains its diagnostics on failure.

    Args:
        command: Converter executable and its arguments.
        tool: Human-readable converter name.
        timeout: Maximum time in seconds.

    Returns:
        The successful completed process, including its captured stdout.

    Raises:
        RuntimeError: The converter failed or timed out.
    """
    try:
        return subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()[-_STDERR_LIMIT:]
        detail = f": {stderr}" if stderr else ""
        raise RuntimeError(
            f"{tool} failed with exit status {exc.returncode}{detail}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"{tool} timed out after {timeout:g} seconds; "
            "adjust CTA_CONVERTER_TIMEOUT_S if needed."
        ) from exc
