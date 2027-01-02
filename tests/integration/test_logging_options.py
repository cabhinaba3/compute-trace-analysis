"""Tests of ``-v``, ``--log-level``, ``--log-file`` and ``CTA_LOG``."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
from importlib import metadata
import json
import logging
import os
import pathlib
import re
import sqlite3
import subprocess
import sys
import time
from typing import Any
import warnings

import pytest
import typer
from typer import testing

import cta
from cta import log
from cta.cli import app as cli_app
from cta.cli import output
from tests._fixtures import kineto
from tests._fixtures import logs
from tests._fixtures import nsys

_runner = testing.CliRunner()


@pytest.fixture(autouse=True)
def _unchanged_cta_logger() -> Iterator[None]:
    """Fails a test whose command leaves logging or warnings changed."""
    root = logging.getLogger("cta")
    before = (root.level, root.propagate, list(root.handlers))
    format_warning = warnings.formatwarning
    yield
    assert warnings.formatwarning is format_warning
    assert (root.level, root.propagate, root.handlers) == before


@pytest.fixture(scope="module")
def traces(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    """Writes two small traces; the second is 1.5 times slower.

    Returns:
        Their paths and a shared ``--cache-dir``, as arguments of a command.
    """
    folder = tmp_path_factory.mktemp("traces")
    paths = [folder / "a.json", folder / "b.json"]
    for path, scale in zip(paths, (1.0, 1.5), strict=True):
        kineto.write_trace(path, attn_us=400 * scale, gemm_us=600 * scale)
    return [*map(str, paths), "--cache-dir", str(folder / "cache")]


def _run(*args: str, **options: Any) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "CTA_LOG"}
    env |= options.pop("env", {})
    options = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        **options,
    }
    return subprocess.run(
        [sys.executable, "-m", "cta", *args],
        env=env,
        text=True,
        timeout=120,
        **options,
    )


def _events(path: pathlib.Path) -> list[str]:
    return [json.loads(line)["event"] for line in _lines(path)]


def _lines(path: pathlib.Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _unwrapped(text: str) -> str:
    """Returns an error message without its colours and the box around it."""
    return re.sub(r"[\s│]+", " ", re.sub(r"\x1b\[[0-9;]*m", "", text))


def _commands(command: Any, name: str = "cta") -> Iterator[tuple[str, Any]]:
    yield name, command
    if not hasattr(command, "commands"):
        return
    for child_name, child in command.commands.items():
        yield from _commands(child, f"{name} {child_name}")


def test_every_command_has_the_logging_options() -> None:
    commands = dict(_commands(typer.main.get_command(cli_app.app)))
    assert {"cta", "cta compare", "cta cache", "cta cache clear"} <= set(
        commands
    )
    for name, command in commands.items():
        flags = {flag for param in command.params for flag in param.opts}
        assert {"-v", "--log-level", "--log-file"} <= flags, name


@pytest.mark.parametrize(
    ("args", "level"),
    [
        (["cache", "status", "-v"], "INFO"),
        (["-v", "cache", "status"], "INFO"),
        (["-v", "cache", "status", "-v"], "DEBUG"),
        (["cache", "-v", "status"], "INFO"),
        (["-v", "cache", "-v", "status"], "DEBUG"),
        (["--log-level", "off", "cache", "--log-level=info", "status"], "INFO"),
        (["cache", "status", "-vv"], "DEBUG"),
        (["cache", "status", "--log-level", "debug"], "DEBUG"),
        (["--log-level", "debug", "cache", "status"], "DEBUG"),
        (["cache", "status", "-v", "--log-level", "debug"], "DEBUG"),
        (["--log-level", "off", "cache", "status", "--log-level=info"], "INFO"),
        (["-v", "cache", "status", "--log-level", "engine=debug"], "INFO"),
        (["cache", "status", "--log-level", "cli=debug"], "DEBUG"),
        (["cache", "status", "--log-level", "off"], None),
        (["cache", "status", "--log-level", "ingest=debug"], None),
        (["cache", "status"], None),
    ],
)
def test_options_work_before_and_after_the_command(
    args: list[str],
    level: str | None,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cta.ingest import cache

    def fail(self: cache.CacheStore) -> dict[str, int]:
        raise typer.Exit(3) from ValueError("the cause")

    monkeypatch.setattr(cache.CacheStore, "status", fail)
    result = _runner.invoke(
        cli_app.app, [*args, "--cache-dir", str(tmp_path / "none")]
    )
    assert result.exit_code == 3
    lines = result.stderr.splitlines()
    expected = {
        None: [],
        "INFO": ["INFO", "INFO"],
        "DEBUG": ["INFO", "DEBUG", "INFO"],
    }[level]
    assert [line.split()[1] for line in lines] == expected
    if lines:
        assert "cache status" in lines[0]
        assert "exit code 3" in lines[-1]


@pytest.mark.parametrize(
    ("error", "exit_code"),
    [
        (KeyboardInterrupt(), 130),
        (SystemExit(7), 7),
        (SystemExit("a message"), 1),
        (SystemExit(), 0),
        (typer.Exit(3), 3),
        (typer.BadParameter("wrong"), 2),
        (ValueError("a bug"), 1),
    ],
)
def test_logged_exit_code_is_that_of_the_process(
    error: BaseException,
    exit_code: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cta.ingest import cache

    def fail(self: cache.CacheStore) -> dict[str, int]:
        raise error

    monkeypatch.setattr(cache.CacheStore, "status", fail)
    result = _runner.invoke(
        cli_app.app, ["cache", "status", "-v", "--cache-dir", str(tmp_path)]
    )
    assert result.exit_code == exit_code
    assert f"ended with exit code {exit_code} " in result.stderr


@pytest.mark.parametrize(
    ("args", "option"),
    [
        (["--log-level", "loud"], "--log-level"),
        (["--log-level", ""], "--log-level"),
        (["--log-file", os.devnull], "--log-file"),
        (["--log-file", "/no/such/folder/run.jsonl"], "--log-file"),
    ],
)
def test_bad_option_fails_before_the_command_runs(
    args: list[str], option: str, tmp_path: pathlib.Path
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    result = _runner.invoke(
        cli_app.app, ["cache", "clear", "--cache-dir", str(cache_dir), *args]
    )
    assert result.exit_code == 2
    assert option in _unwrapped(result.stderr)
    assert cache_dir.exists()


def test_cta_log_sets_the_level_unless_an_option_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    command = ["cache", "status", "--cache-dir", str(tmp_path)]
    monkeypatch.setenv("CTA_LOG", " info ")
    assert _runner.invoke(cli_app.app, command).stderr.count("INFO") == 2
    result = _runner.invoke(cli_app.app, [*command, "--log-level", "off"])
    assert result.stderr == ""


def test_unknown_cta_log_value_does_not_fail_the_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("CTA_LOG", "loud")
    command = ["cache", "status", "--cache-dir", str(tmp_path)]
    result = _runner.invoke(cli_app.app, command)
    assert result.exit_code == 0
    assert "CTA_LOG is ignored" in result.stderr
    assert "INFO" not in result.stderr


def test_unknown_package_version_does_not_fail_the_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    def missing(package: str) -> str:
        raise metadata.PackageNotFoundError(package)

    monkeypatch.setattr(metadata, "version", missing)
    result = _runner.invoke(
        cli_app.app, ["cache", "status", "-v", "--cache-dir", str(tmp_path)]
    )
    assert result.exit_code == 0
    assert "polars=unknown" in result.stderr


def test_repeated_runs_do_not_add_up(tmp_path: pathlib.Path) -> None:
    command = ["cache", "status", "--cache-dir", str(tmp_path)]
    counts = [
        _runner.invoke(cli_app.app, [*command, *flags]).stderr.count("\n")
        for flags in (["-v"], [], ["-v"], ["-v"])
    ]
    assert counts == [2, 0, 2, 2]


def test_log_file_works_before_and_after_the_command(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "run.jsonl"
    command = ["cache", "status", "--cache-dir", str(tmp_path)]
    option = ["--log-file", str(path)]
    other = ["--log-file", str(tmp_path / "other.jsonl")]
    for args in (
        [*option, *command],
        ["cache", *option, *command[1:]],
        [*command, *option],
        [*other, *command, *option],
    ):
        result = _runner.invoke(cli_app.app, args)
        assert (result.exit_code, result.stderr) == (0, "")
    assert _events(path) == ["run.start", "run.end"] * 4
    assert not (tmp_path / "other.jsonl").exists()


def test_time_of_a_run_is_in_milliseconds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cta.ingest import cache

    def status(self: cache.CacheStore) -> dict[str, int]:
        time.sleep(0.05)
        return {"entries": 0, "bytes": 0}

    monkeypatch.setattr(cache.CacheStore, "status", status)
    path = tmp_path / "run.jsonl"
    _runner.invoke(cli_app.app, ["cache", "status", "--log-file", str(path)])
    assert logs.read(path).data("run.end")["dur_ms"] >= 50


def test_help_and_version_create_no_log_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    for args in (["compare", "--help"], ["--version"], ["--help"]):
        result = _runner.invoke(cli_app.app, ["--log-file", str(path), *args])
        assert result.exit_code == 0
    assert not path.exists()


def test_log_file_never_changes_a_trace(traces: list[str]) -> None:
    trace = pathlib.Path(traces[0])
    before = trace.read_bytes()
    result = _runner.invoke(
        cli_app.app, ["compare", *traces, "--log-file", str(trace)]
    )
    assert result.exit_code == 2
    assert "not a CTA log" in _unwrapped(result.stderr)
    assert trace.read_bytes() == before


def test_json_output_is_the_same_with_logging(
    traces: list[str], tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "run.jsonl"
    command = ["compare", *traces, "--format", "json"]
    plain = _run(*command)
    verbose = _run(*command, "-vv", "--log-file", str(path))
    file_only = _run(*command, "--log-file", str(path))
    assert plain.returncode == 0
    assert (plain.stderr, file_only.stderr) == ("", "")
    reports = [json.loads(r.stdout) for r in (plain, verbose, file_only)]
    for report in reports:
        del report["created_at"]
    assert reports[0] == reports[1] == reports[2]
    assert len(verbose.stderr.splitlines()) >= 2
    events = _events(path)
    second = events.index("run.start", 1)
    assert set(events[:second]) == set(events[second:])
    assert events[second - 1] == events[-1] == "run.end"


def test_failed_gate_exits_with_2_with_and_without_logging(
    traces: list[str],
) -> None:
    command = ["compare", *traces, "--gate", "mean_step_ms:+5%"]
    plain = _runner.invoke(cli_app.app, command)
    verbose = _runner.invoke(cli_app.app, [*command, "-v"])
    assert plain.exit_code == verbose.exit_code == 2
    assert "exit code 2" in verbose.stderr
    assert "Gate failed" in plain.stdout
    assert plain.stdout == verbose.stdout


def test_reader_of_stderr_that_has_gone_does_not_change_the_exit_code(
    traces: list[str],
) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        result = _run(
            "compare", *traces, "--format", "json", "-vv", stderr=write_end
        )
    finally:
        os.close(write_end)
    assert result.returncode == 0
    assert json.loads(result.stdout)


def test_closed_stderr_does_not_change_the_result(
    traces: list[str], tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "run.jsonl"
    result = subprocess.run(
        ["sh", "-c", 'exec "$@" 2>&-', "sh", sys.executable, "-m", "cta"]
        + ["compare", *traces, "--format", "json", "-v"]
        + ["--log-file", str(path)],
        stdout=subprocess.PIPE,
        timeout=120,
    )
    assert result.returncode == 0
    assert json.loads(result.stdout)
    events = _events(path)
    assert {"cache.key", "analysis.run"} < set(events)
    assert (events[0], events[-1]) == ("run.start", "run.end")


def test_records_stay_on_one_line_in_a_narrow_plain_terminal(
    tmp_path: pathlib.Path,
) -> None:
    result = _run(
        "analyze",
        str(tmp_path / "größe"),
        "-vv",
        env={"COLUMNS": "20", "LC_ALL": "C", "PYTHONUTF8": "0"}
        | {"PYTHONCOERCECLOCALE": "0", "PYTHONIOENCODING": "ascii"},
    )
    assert result.returncode == 2
    records = [s for s in result.stderr.splitlines() if " cli.options: " in s]
    assert [line.split()[1] for line in records] == ["INFO", "DEBUG", "INFO"]
    assert result.stderr.isascii()
    assert "Traceback" not in result.stderr


def test_log_file_holds_the_traceback_of_an_error(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "run.jsonl"
    result = _runner.invoke(
        cli_app.app,
        ["analyze", str(tmp_path / "none"), "--log-file", str(path)],
    )
    assert result.exit_code == 2
    (error,) = logs.read(path).of("run.error")
    assert "FileNotFoundError: Trace path does not exist" in error["exc"]


def test_arguments_of_a_profiled_program_are_not_logged(
    tmp_path: pathlib.Path,
) -> None:
    script = tmp_path / "train.py"
    script.write_text("import sys; sys.exit(3)")
    path = tmp_path / "run.jsonl"
    result = _run(
        *("profile", "cprofile", "-vv", "--log-file", str(path)),
        *("-o", str(tmp_path / "out"), "--", sys.executable, str(script)),
        *("-v", "--token", "canary"),
        env={"SECRET": "canary"},
    )
    assert result.returncode == 3
    events = _events(path)
    assert (events[0], events[-2:]) == ("run.start", ["run.error", "run.end"])
    assert {"profile.setup", "profile.command", "bundle.discarded"} < set(
        events
    )
    assert "ProfileCommandError" in path.read_text()
    assert "canary" not in path.read_text()
    logged = [s for s in result.stderr.splitlines() if "cli.options: " in s]
    assert len(logged) == 3
    assert not any("canary" in line for line in logged)


def test_warning_text_of_a_profiling_run_is_not_logged(
    tmp_path: pathlib.Path,
) -> None:
    code = (
        "import warnings\n"
        "from cta import log\n"
        "from cta.cli import app\n"
        "from cta.cli import output\n"
        "from cta.ingest import cache\n"
        "from cta.profiling import runner\n"
        "def profile_command(*args, **kwargs):\n"
        "    with log.fields(program='canary'):\n"
        "        log.warn('site', '--x=%s', 'canary', path='canary')\n"
        "    cache.warn('canary in a trace')\n"
        "    output.print_warning('option', 'canary in an option')\n"
        "    warnings.warn('canary elsewhere', FutureWarning)\n"
        "    raise ValueError('no output')\n"
        "runner.profile_command = profile_command\n"
        "app.main()\n"
    )
    path = tmp_path / "run.jsonl"
    result = subprocess.run(
        [sys.executable, "-c", code, "profile", "tensorrt"]
        + ["--log-file", str(path), "--", "trtexec"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "warning: --x=canary\n" in result.stderr
    assert result.stderr.count("canary") >= 4
    logged = [json.loads(line) for line in _lines(path)]
    warned = [r for r in logged if r["level"] == "warning"]
    assert [r["event"] for r in warned] == [
        "site",
        "ingest.warning",
        "option",
        "warning.shown",
    ]
    assert warned[-1]["data"] == {
        "category": "FutureWarning",
        "origin": "<string>:12",
    }
    assert "canary" not in path.read_text()


def test_only_a_profiling_run_hides_the_text_of_warnings(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        for log_text in (False, True):
            with (
                output.warnings_as_lines(log_text=log_text),
                log.fields(rank=1, other="x"),
            ):
                output.print_warning("option", "a text")
    logged = [json.loads(line) for line in _lines(path)]
    assert [(record["msg"], record["data"]) for record in logged] == [
        ("the text is not logged", {"rank": 1}),
        ("a text", {"rank": 1, "other": "x"}),
    ]


@pytest.mark.parametrize("before", [[], ["--arg", "-v"], ["-v"]])
@pytest.mark.parametrize(
    ("after", "flag"),
    [
        (["-v"], "-v"),
        (["-vv"], "-v"),
        (["--verbose"], "--verbose"),
        (["--log-level", "info"], "--log-level"),
        (["--log-level=info"], "--log-level"),
        (["--log-file", "run.jsonl"], "--log-file"),
        (["--label", "x", "-v"], "-v"),
        (["-v", "--", "x"], "-v"),
    ],
)
def test_logging_option_after_the_program_needs_two_dashes(
    before: list[str],
    after: list[str],
    flag: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "train.py"
    script.write_text("open('ran', 'w')")
    command = ["profile", "cprofile", *before, "-o", "out"]
    result = _runner.invoke(
        cli_app.app, [*command, sys.executable, "train.py", *after]
    )
    assert result.exit_code == 2
    message = _unwrapped(result.stderr)
    assert flag in message
    assert "put '--' before the program" in message
    assert list(tmp_path.iterdir()) == [script]


@pytest.mark.parametrize(
    ("args", "program"),
    [
        (["-v", "profile", "cprofile", "python", "x.py"], ["python", "x.py"]),
        (["profile", "-v", "cprofile", "python", "x.py"], ["python", "x.py"]),
        (["profile", "cprofile", "-v", "python", "x.py"], ["python", "x.py"]),
        (["profile", "cprofile", "--", "x.py", "-v"], ["x.py", "-v"]),
        (["profile", "--", "cprofile", "x.py", "-v"], ["x.py", "-v"]),
        (["profile", "cprofile", "x.py", "--", "-v"], ["x.py", "-v"]),
        (["profile", "cprofile", "--arg", "-v", "x.py"], ["x.py"]),
        (["profile", "cprofile", "x.py", "--arg", "-v"], ["x.py"]),
        (["profile", "cprofile", "x.py", "--label", "-v"], ["x.py"]),
        (["profile", "cprofile", "-v", "--", "x.py", "-v"], ["x.py", "-v"]),
    ],
)
def test_other_places_of_a_logging_option_are_allowed(
    args: list[str], program: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cta.profiling import runner

    commands = []

    def profile_command(
        profiler: str, command: list[str], **options: Any
    ) -> None:
        commands.append((profiler, list(command)))
        raise SystemExit(0)

    monkeypatch.setattr(runner, "profile_command", profile_command)
    result = _runner.invoke(cli_app.app, args)
    assert (result.exit_code, commands) == (0, [("cprofile", program)])


def test_profiled_program_keeps_its_own_flags(tmp_path: pathlib.Path) -> None:
    script = tmp_path / "train.py"
    script.write_text("import sys; print(sys.argv[1:], file=sys.stderr)")
    result = _run(
        *("profile", "cprofile", "-v", "-o", str(tmp_path / "out")),
        *("--", sys.executable, str(script), "-v", "--log-level", "x"),
    )
    assert result.returncode == 0, result.stderr
    assert "['-v', '--log-level', 'x']" in result.stderr
    assert "DEBUG" not in result.stderr


@pytest.mark.parametrize("folder", ["out", "out/logs", "link"])
def test_log_file_inside_the_profile_folder_is_refused(
    folder: str, tmp_path: pathlib.Path
) -> None:
    out_dir = tmp_path / "out"
    (out_dir / "logs").mkdir(parents=True)
    (tmp_path / "link").symlink_to(out_dir)
    result = _runner.invoke(
        cli_app.app,
        ["profile", "cprofile", "-o", str(out_dir)]
        + ["--log-file", str(tmp_path / folder / "run.jsonl")]
        + ["--", sys.executable, "-c", "pass"],
    )
    assert result.exit_code == 2
    assert "inside --out-dir" in _unwrapped(result.stderr)
    assert not list(out_dir.rglob("*.jsonl"))


def _write_trace_without_steps(path: pathlib.Path, **options: Any) -> str:
    path.parent.mkdir(exist_ok=True)
    nsys.write_sqlite(path, **options)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("DELETE FROM NVTX_EVENTS")
        connection.commit()
    return str(path)


@pytest.mark.parametrize("is_copy", [True, False])
def test_traces_with_the_same_file_name_each_show_their_warning(
    is_copy: bool, tmp_path: pathlib.Path
) -> None:
    paths = [tmp_path / "a" / "t.sqlite", tmp_path / "b" / "t.sqlite"]
    _write_trace_without_steps(paths[0], gemm_us=800)
    _write_trace_without_steps(paths[1], gemm_us=800 if is_copy else 900)
    assert (paths[0].read_bytes() == paths[1].read_bytes()) == is_copy
    log_file = tmp_path / "run.jsonl"
    command = ["compare", *map(str, paths)]
    command += ["--cache-dir", str(tmp_path / "cache")]
    for _ in ("ingested", "from the cache"):
        result = _run(*command, "--log-file", str(log_file))
        assert result.returncode == 0
        lines = sorted(result.stderr.splitlines())
        assert [line.split(" (e.g.")[0] for line in lines] == [
            "warning: t_0: t.sqlite: no NVTX step markers",
            "warning: t_1: t.sqlite: no NVTX step markers",
        ]
    assert _events(log_file).count("ingest.warning") == 4


def test_log_file_of_a_python_session_gets_every_warning(
    tmp_path: pathlib.Path,
) -> None:
    paths = [
        _write_trace_without_steps(tmp_path / name / "t.sqlite")
        for name in ("a", "b")
    ]
    log_file = tmp_path / "run.jsonl"
    with log.configure("off", file=log_file):
        for _ in range(2):
            with pytest.warns(log.CtaWarning) as caught:
                cta.compare(*paths, cache_dir=tmp_path / "cache")
            assert len(caught) == 2
    logged = [json.loads(line) for line in _lines(log_file)]
    messages = [r["msg"] for r in logged if r["event"] == "ingest.warning"]
    assert sorted(text.split(" (e.g.")[0] for text in messages) == [
        "t_0: t.sqlite: no NVTX step markers",
        "t_0: t.sqlite: no NVTX step markers",
        "t_1: t.sqlite: no NVTX step markers",
        "t_1: t.sqlite: no NVTX step markers",
    ]


@pytest.mark.parametrize(
    "command", [["compare"], ["plot", "--kind", "all", "--format", "svg"]]
)
def test_ignored_warmup_is_printed_and_logged_once_per_trace(
    command: list[str], traces: list[str], tmp_path: pathlib.Path
) -> None:
    log_file = tmp_path / "run.jsonl"
    result = _run(
        *(*command, *traces, "--warmup-steps", "1000"),
        *("--out-dir", str(tmp_path / "out"), "--log-file", str(log_file)),
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("nothing was skipped") == 2
    logged = [json.loads(line) for line in _lines(log_file)]
    warned = [r["data"] for r in logged if r["level"] == "warning"]
    assert [(w["group"], w["trials"], w["format"]) for w in warned] == [
        ("a", [0], "kineto"),
        ("b", [0], "kineto"),
    ]
    assert {w["warmup_steps"] for w in warned} == {1000}


def test_verbose_does_not_print_a_warning_twice(
    tmp_path: pathlib.Path,
) -> None:
    trace = _write_trace_without_steps(tmp_path / "t.sqlite")
    result = _run(
        "analyze", trace, "-vv", "--cache-dir", str(tmp_path / "cache")
    )
    is_record = re.compile(r"\d\d:\d\d:\d\d\.\d{3} ")
    lines = result.stderr.splitlines()
    (warning,) = [line for line in lines if not is_record.match(line)]
    assert warning.startswith("warning: t.sqlite: no NVTX step markers")
    assert result.stderr.count("no NVTX step markers") == 1


@pytest.mark.parametrize(("action", "exit_code"), [("ignore", 0), ("error", 1)])
def test_python_still_decides_about_warnings(
    action: str, exit_code: int, tmp_path: pathlib.Path
) -> None:
    trace = _write_trace_without_steps(tmp_path / "t.sqlite")
    result = _run(
        "analyze",
        trace,
        "--cache-dir",
        str(tmp_path / "cache"),
        env={"PYTHONWARNINGS": f"{action}::RuntimeWarning"},
    )
    assert result.returncode == exit_code
    assert "warning: " not in result.stderr
    assert ("CtaWarning" in result.stderr) == (action == "error")


def test_only_warnings_of_cta_lose_their_source_line() -> None:
    original = warnings.formatwarning
    place = ("/x/cta/dag.py", 3)
    with pytest.raises(KeyError), output.warnings_as_lines():
        other = RuntimeWarning("divide by zero")
        assert warnings.formatwarning(
            other, RuntimeWarning, *place
        ) == original(other, RuntimeWarning, *place)
        own = log.CtaWarning("two\nlines, 50% bad")
        line = warnings.formatwarning(own, log.CtaWarning, *place)
        assert line == "warning: two\\nlines, 50% bad\n"
        raise KeyError("x")
    assert warnings.formatwarning is original


def test_numpy_warning_keeps_its_source_line(tmp_path: pathlib.Path) -> None:
    log_file = tmp_path / "run.jsonl"
    code = (
        "import numpy as np\n"
        "from cta.cli import app\n"
        "from cta.ingest import cache\n"
        "def status(self):\n"
        "    np.array([1.0]) / np.array([0.0])\n"
        "    return {'entries': 0, 'bytes': 0}\n"
        "cache.CacheStore.status = status\n"
        "app.main()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, "cache", "status"]
        + ["--log-file", str(log_file)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    assert result.returncode == 0
    assert "<string>:5: RuntimeWarning: divide by zero" in result.stderr
    (warned,) = [
        json.loads(line)
        for line in _lines(log_file)
        if '"level":"warning"' in line
    ]
    assert warned["event"] == "warning.shown"
    assert "divide by zero" in warned["msg"]
    assert warned["data"] == {
        "category": "RuntimeWarning",
        "origin": "<string>:5",
    }


def test_warning_about_an_option_is_one_logged_line(
    traces: list[str], tmp_path: pathlib.Path
) -> None:
    manifest = tmp_path / "compare.yaml"
    manifest.write_text(
        "groups:\n"
        f"  - {{label: a, path: {json.dumps(traces[0])}}}\n"
        f"  - {{label: b, path: {json.dumps(traces[1])}}}\n"
    )
    log_file = tmp_path / "run.jsonl"
    result = _run(
        *("compare", *traces, "--manifest", str(manifest)),
        *("--log-file", str(log_file)),
        env={"COLUMNS": "20"},
    )
    message = "Positional traces are ignored when --manifest is given."
    assert result.stderr == f"warning: {message}\n"
    logged = [json.loads(line) for line in _lines(log_file)]
    assert [
        (r["event"], r["msg"]) for r in logged if r["level"] == "warning"
    ] == [("cli.traces_ignored", message)]


@pytest.mark.parametrize("state", ["cold", "warm"])
def test_verbose_comparison_is_short_and_names_no_folder(
    state: str, tmp_path: pathlib.Path
) -> None:
    paths = [tmp_path / "secret_folder" / name for name in ("a", "b")]
    for path in paths:
        for rank in range(4):
            (path / f"node{rank}").mkdir(parents=True)
            kineto.write_trace(path / f"node{rank}" / f"t.rank{rank}.json")
    command = ["compare", *map(str, paths), "-v", "--cache-dir"]
    command += [str(tmp_path / "cache"), "--gate", "mean_step_ms:+5%"]
    runs = [_runner.invoke(cli_app.app, command)]
    if state == "warm":
        runs.append(_runner.invoke(cli_app.app, command))
    assert [run.exit_code for run in runs] == [0] * len(runs)
    lines = runs[-1].stderr.splitlines()
    assert 8 <= len(lines) <= 20
    assert "secret_folder" not in runs[-1].stderr
    assert sum("read from the cache" in line for line in lines) == 2


def test_command_line_options_that_replace_the_manifest_are_logged(
    traces: list[str], tmp_path: pathlib.Path
) -> None:
    manifest = tmp_path / "sweep.yaml"
    manifest.write_text(
        f"groups: [{{path: {traces[0]}}}, {{path: {traces[1]}}}]\n"
        "config: {warmup_steps: 1, max_steps: }"
    )
    path = tmp_path / "run.jsonl"
    result = _runner.invoke(
        cli_app.app,
        ["compare", "--manifest", str(manifest), "--warmup-steps", "2"]
        + [*traces[2:], "--log-file", str(path)],
    )
    assert result.exit_code == 0, result.exception
    records = logs.read(path)
    assert records.data("manifest.loaded") == {
        "name": "sweep.yaml",
        "labels": ["group_0", "group_1"],
        "options": ["warmup_steps"],
        "without_value": ["max_steps"],
    }
    assert records.data("config.overridden") == {
        "options": ["warmup_steps", "cache_dir"]
    }
    assert records.data("config.resolved")["warmup_steps"] == 2


def test_plot_command_logs_what_it_draws_and_skips(
    traces: list[str], tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "run.jsonl"
    command = ["plot", *traces, "--kind", "all", "--format", "svg"]
    command += ["--out-dir", str(tmp_path / "figs"), "--log-file", str(path)]
    command += ["-O", "rank=0", "-O", "labels=a", "-O", "tpo=3"]
    result = _runner.invoke(cli_app.app, command)
    assert result.exit_code == 0, result.output
    records = logs.read(path)
    drawn = {file.stem for file in (tmp_path / "figs").iterdir()}
    done = records.data("plot.done")
    assert records.of("plot.done")[0]["msg"].startswith(f"{len(drawn)} plot")
    assert drawn
    assert drawn.isdisjoint(done["skipped"])
    reasons = {r["data"]["kind"] for r in records.of("plot.skipped")}
    assert reasons == set(done["skipped"])
    assert records.data("plot.options_unused") == {"options": ["tpo"]}
    filtered = [record["data"] for record in records.of("plot.filtered")]
    assert filtered
    assert all(data["rows_before"] > data["rows_after"] for data in filtered)
    sources = records.data("plot.sources")["table_rows"]
    assert {data["rows_before"] for data in filtered} <= set(sources.values())
    built = {r["data"]["kind"] for r in records.of("plot.build")}
    assert drawn <= built
    files = {r["data"]["file"] for r in records.of("plot.draw")}
    assert {pathlib.Path(file).stem for file in files} == drawn


def test_rank_that_a_trace_lacks_is_printed_without_logging(
    traces: list[str],
) -> None:
    result = _run("compare", *traces, "--ranks", "0,7,8")
    assert result.returncode == 0
    assert result.stderr.splitlines() == [
        "warning: a: --ranks asks for 7-8, but the trace has 0",
        "warning: b: --ranks asks for 7-8, but the trace has 0",
    ]
    assert _run("compare", *traces, "--ranks", "0").stderr == ""


def test_plot_of_a_manifest_warns_once_about_a_missing_device(
    traces: list[str], tmp_path: pathlib.Path
) -> None:
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        f"groups: [{{label: a, path: {traces[0]}}}]\n"
        "config: {devices: [0, 5]}\n"
    )
    command = ["plot", "--manifest", str(manifest_path), "--kind", "all"]
    command += ["--format", "svg", "--out-dir", str(tmp_path / "figs")]
    result = _run(*command, *traces[2:])
    assert result.returncode == 0, result.stderr
    assert result.stderr.splitlines() == [
        "warning: a: --devices asks for 5, but the trace has 0"
    ]
