"""Regression tests for failed external trace converters."""

import os
import pathlib
import sys

import pytest
from typer import testing

from cta.adapters.nsys import reader as nsys_reader
from cta.cli import app as cli_app

cli_runner = testing.CliRunner()


@pytest.mark.parametrize("tool", ["nsys", "ncu", "perf"])
def test_converter_failure_reports_stderr_and_exit_status(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    executable = tmp_path / tool
    executable.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = record ]; then\n'
        '  while [ "$1" != -o ]; do shift; done\n'
        '  touch "$2"; exit 0\n'
        "fi\n"
        'echo "report is corrupt" >&2\n'
        "exit 3\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setitem(sys.modules, "ncu_report", None)
    if tool == "perf":
        out = tmp_path / "bundle"
        args = [
            "profile",
            "perf",
            "-o",
            str(out),
            "--opt",
            f"executable={executable}",
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    else:
        report = tmp_path / f"run.{tool}-rep"
        report.write_bytes(b"report")
        args = ["analyze", str(report), "--cache-dir", str(tmp_path / "cache")]
    result = cli_runner.invoke(cli_app.app, args)
    assert result.exit_code == 2, result.exception
    assert tool in result.stderr
    assert "exit status 3" in result.stderr
    assert "report is corrupt" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "bundle").exists()


def test_converter_timeout_names_configuration(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "nsys"
    executable.write_text("#!/bin/sh\nexec sleep 2\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(nsys_reader, "_CONVERTER_TIMEOUT_S", 0.05)
    report = tmp_path / "run.nsys-rep"
    report.write_bytes(b"report")
    result = cli_runner.invoke(
        cli_app.app,
        ["analyze", str(report), "--cache-dir", str(tmp_path / "cache")],
    )
    assert result.exit_code == 2, result.exception
    assert "nsys" in result.stderr
    assert "timed out" in result.stderr
    assert "CTA_CONVERTER_TIMEOUT_S" in result.stderr.replace("\n", "")
