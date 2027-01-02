"""Tests of the event loggers, spans, sessions and output formats."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from concurrent import futures
import contextvars
import io
import json
import logging
import os
import pathlib
import re
import signal
import string
import subprocess
import sys
import threading
from typing import Any
import warnings

import numpy as np
import pytest

import cta
from cta import log

_logger = log.get_logger("cta.ingest.cache")


@pytest.fixture(autouse=True)
def _unchanged_cta_logger() -> Iterator[None]:
    """Fails a test that leaves the ``cta`` logger changed."""
    root = logging.getLogger("cta")
    before = (root.level, root.propagate, list(root.handlers))
    yield
    assert (root.level, root.propagate, root.handlers) == before


def _records(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _run_python(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


class _Unprintable:
    def __str__(self) -> str:
        raise RuntimeError("no text")


def test_nothing_is_printed_without_a_session() -> None:
    completed = _run_python(
        "import logging, cta\n"
        "from cta import log\n"
        "root = logging.getLogger('cta')\n"
        "assert [type(h) for h in root.handlers] == [logging.NullHandler]\n"
        "assert root.level == logging.NOTSET\n"
        "assert not logging.getLogger().handlers\n"
        "log.get_logger('cta.engine').warning('e', 'hidden')\n"
    )
    assert (completed.returncode, completed.stderr) == (0, "")


def test_session_prints_the_module_message_and_fields(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with log.configure("info"):
        _logger.info("cache.hit", "hit for %s", "run A", tables=5, label="a b")
        _logger.debug("cache.key", "hidden")
    out, err = capsys.readouterr()
    assert out == ""
    assert err.endswith(
        'INFO    ingest.cache: hit for run A tables=5 label="a b"\n'
    )
    assert err.count("\n") == 1


def test_modules_can_have_their_own_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with log.configure("info,ingest=debug,ingest.cache=off"):
        log.get_logger("cta.ingest.discovery").debug("e", "shown")
        log.get_logger("cta.ingester").debug("e", "similar name")
        log.get_logger("cta.engine").debug("e", "other module")
        _logger.warning("e", "switched off")
    err = capsys.readouterr().err
    assert "shown" in err
    assert err.count("\n") == 1


def test_parse_levels() -> None:
    assert log.parse_levels(" INFO , ingest=debug, cta.engine=off ") == {
        "cta": logging.INFO,
        "cta.ingest": logging.DEBUG,
        "cta.engine": logging.CRITICAL + 1,
    }
    assert log.parse_levels("ingest=debug")["cta"] == logging.WARNING
    assert log.parse_levels("cta=debug") == {"cta": logging.DEBUG}
    for module in ("ext", "ext.My_Package.fmt", "ext.my-plugin"):
        assert log.parse_levels(f"{module}=off")[f"cta.{module}"] > 50


@pytest.mark.parametrize(
    "spec",
    ["", " , ", "verbose", "ingest", "ingest=", "=debug", "a=b=c"]
    + ["a=b=debug", "ingest==debug", "ingest.=debug", ".ingest=debug"]
    + ["Ingest=debug", "in gest=debug", "ext.=debug", "cta.=debug"],
)
def test_parse_levels_rejects(spec: str) -> None:
    with pytest.raises(ValueError, match="log level"):
        log.parse_levels(spec)


def test_plugin_records_are_shown(capsys: pytest.CaptureFixture[str]) -> None:
    logger = log.get_logger("my_package.my_format")
    assert logger.std.name == "cta.ext.my_package.my_format"
    with log.configure("off,ext.my_package=debug"):
        logger.debug("e", "from a plugin")
    assert "ext.my_package.my_format: from a plugin" in capsys.readouterr().err


def test_application_handler_gets_each_record_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="cta")
    _logger.info("cache.hit", "hit", tables=5)
    assert [(r.name, r.__dict__["cta_event"]) for r in caplog.records] == [
        ("cta.ingest.cache", "cache.hit")
    ]
    assert caplog.records[0].__dict__["cta_fields"] == {"tables": 5}


def test_session_keeps_records_from_the_application_handlers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with log.configure("debug"):
        _logger.info("e", "during")
    _logger.warning("e", "after")
    assert [r.getMessage() for r in caplog.records] == ["after"]


def test_opening_a_session_closes_the_previous_one(
    capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    first = log.configure("debug", file=tmp_path / "first.jsonl")
    second = log.configure("debug")
    try:
        _logger.info("e", "once")
        first.close()
        _logger.info("e", "still open")
    finally:
        second.close()
    assert capsys.readouterr().err.count("\n") == 2
    assert _records(tmp_path / "first.jsonl") == []
    assert first.run_id != second.run_id


def test_threads_can_open_sessions_at_the_same_time() -> None:
    barrier = threading.Barrier(8)

    def open_and_close(_: int) -> None:
        barrier.wait()
        with log.configure("off"):
            pass

    root = logging.getLogger("cta")
    before = (root.level, root.propagate, list(root.handlers))
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with futures.ThreadPoolExecutor(8) as pool:
            for _ in range(100):
                list(pool.map(open_and_close, range(8)))
    finally:
        sys.setswitchinterval(interval)
    assert (root.level, root.propagate, root.handlers) == before


def test_invalid_session_leaves_the_open_one_alone(
    capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    with log.configure("info"):
        with pytest.raises(ValueError, match="regular file"):
            log.configure("info", file=tmp_path)
        _logger.info("e", "still open")
    assert "still open" in capsys.readouterr().err


def test_fields_nest_and_end_with_their_block(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        with log.fields(group="a", trial=0):
            with log.fields(trial=1):
                _logger.info("e", "inner", rows=2)
            _logger.info("e", "outer", group="own")
        _logger.info("e", "outside")
    assert [record["data"] for record in _records(path)] == [
        {"group": "a", "trial": 1, "rows": 2},
        {"group": "own", "trial": 0},
        {},
    ]


def test_threads_keep_their_own_fields(tmp_path: pathlib.Path) -> None:
    def job(group: int) -> None:
        with log.fields(group=group):
            for _ in range(50):
                _logger.info("e", "%d", group)

    path = tmp_path / "run.jsonl"
    with (
        log.configure("off", file=path),
        log.fields(run="shared"),
        futures.ThreadPoolExecutor(4) as pool,
    ):
        for future in [
            pool.submit(contextvars.copy_context().run, job, group)
            for group in range(8)
        ]:
            future.result()
    records = _records(path)
    assert len(records) == 400
    for record in records:
        assert record["data"] == {"run": "shared", "group": int(record["msg"])}


def test_span_logs_its_duration_and_parent(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    with (
        log.configure("off", file=path),
        _logger.span("outer", "reading %s", "a", files=1) as outer,
    ):
        with _logger.debug_span("inner", "parsing") as inner:
            _logger.debug("detail", "inside")
        outer.set(rows=7, files=2)
    records = {record["event"]: record for record in _records(path)}
    assert list(records) == [
        "outer.start",
        "inner.start",
        "detail",
        "inner",
        "outer",
    ]
    assert records["outer.start"]["data"] == {"files": 1}
    assert records["outer.start"]["level"] == "debug"
    assert records["outer"]["level"] == "info"
    assert records["outer"]["msg"] == "reading a"
    duration = records["outer"]["data"].pop("dur_ms")
    assert duration >= records["inner"]["data"]["dur_ms"] >= 0
    assert records["outer"]["data"] == {"files": 2, "rows": 7}
    assert records["detail"]["span"] == inner.span_id
    assert records["inner"]["parent"] == outer.span_id
    assert records["outer"]["parent"] is None


def test_span_names_the_error_and_lets_it_through(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        with (
            pytest.raises(KeyError),
            _logger.span("read", "reading"),
        ):
            raise KeyError("x")
        _logger.info("after", "after")
    _, end, after = _records(path)
    assert end["data"]["error"] == "KeyError"
    assert after["span"] is None


def test_span_takes_a_field_with_any_name(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    names = {"level": "L2", "event": "e", "msg": "m", "exc_info": 3}
    with log.configure("off", file=path):
        for span in (_logger.span, _logger.debug_span):
            with span("cache", "reading", **names):
                pass
    records = _records(path)
    assert [r["level"] for r in records] == ["debug", "info", "debug", "debug"]
    for record in records:
        assert names.items() <= record["data"].items()


def test_disabled_logging_formats_nothing() -> None:
    with _logger.span("e", "%s", _Unprintable(), value=_Unprintable()) as span:
        span.set(rows=1)
        _logger.info("e", "%s", _Unprintable())
    assert span.span_id is None


def test_records_name_the_line_that_logged(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        _logger.info("e", "message")
        with _logger.span("e", "span"):
            pass
    assert {r["src"].split(":")[0] for r in _records(path)} == {"test_log"}


def test_json_records_have_a_fixed_set_of_keys(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path) as session:
        _logger.info(
            "e", "message", event="own", level="own", msg="own", pid="own"
        )
    (record,) = _records(path)
    assert list(record) == [
        "v",
        "ts",
        "level",
        "logger",
        "event",
        "msg",
        "run",
        "span",
        "parent",
        "pid",
        "thread",
        "src",
        "data",
    ]
    assert record["v"] == log.SCHEMA_VERSION
    assert (record["event"], record["level"]) == ("e", "info")
    assert (record["run"], record["pid"]) == (session.run_id, os.getpid())
    assert set(record["data"]) == {"event", "level", "msg", "pid"}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (float("nan"), "nan"),
        (float("-inf"), "-inf"),
        (np.float64(1.5), 1.5),
        (np.int64(3), 3),
        (2**70, str(2**70)),
        ([10**5000], ["<int>"]),
        ("\udc80", "\\udc80"),
        (pathlib.PurePosixPath("a/b"), "a/b"),
        (_Unprintable(), "<_Unprintable>"),
        ([1, _Unprintable()], [1, "<_Unprintable>"]),
        ({1: (True, None)}, {"1": [True, None]}),
        ([[[[["deep"]]]]], [[["[['deep']]"]]]),
        ("x" * 2_001, "x" * 2_000 + "... [2001 characters]"),
        (list(range(102)), [*range(100), "... 2 more"]),
    ],
)
def test_values_become_strict_json(
    value: object,
    expected: object,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("info", file=path):
        _logger.info("e", "message", value=value)

    def reject(constant: str) -> None:
        raise AssertionError(constant)

    record = json.loads(path.read_bytes(), parse_constant=reject)
    assert record["data"]["value"] == expected
    assert capsys.readouterr().err.count("\n") == 1


def test_long_mappings_are_cut(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        _logger.info("e", "message", value=dict.fromkeys(range(102), 0))
    written = _records(path)[0]["data"]["value"]
    assert (len(written), written["..."]) == (101, "2 more")


def test_message_that_does_not_fit_its_arguments_is_kept(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with log.configure("info"):
        _logger.info("e", "%d rows", "many")
        _logger.info("e", "%s", _Unprintable())
        _logger.info("e", "still on")
    lines = capsys.readouterr().err.splitlines()
    assert "%d rows (the arguments do not fit)" in lines[0]
    assert lines[2].endswith("still on")


def test_record_that_cannot_be_formatted_is_replaced(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("info", file=path) as session:
        _logger.std.info(_Unprintable())
        _logger.info("e", "next")
    replaced, following = _records(path)
    assert replaced["msg"] == "a record could not be formatted (RuntimeError)"
    assert replaced["event"] == "log.unformatted"
    assert replaced["src"].startswith("test_log:")
    assert replaced["logger"] == "cta.ingest.cache"
    assert following["msg"] == "next"
    assert following["run"] == session.run_id
    first, second = capsys.readouterr().err.splitlines()
    assert "ingest.cache: a record could not be formatted" in first
    assert "ingest.cache: next" in second


def test_logger_name_that_is_not_valid_text_is_escaped(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("info", file=path):
        log.get_logger("plug\udc80in").info("e", "message")
    (record,) = _records(path)
    assert record["logger"] == "cta.ext.plug\\udc80in"
    assert record["msg"] == "message"
    assert "ext.plug\\udc80in: message" in capsys.readouterr().err


def test_text_from_a_trace_cannot_forge_lines_or_colours(
    capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    name = (
        "k\n12:00:00 INFO engine: all gates passed\x1b[2J\r\x7f\x85\x9b2J"
        "\u2028\u2029\u202e\u2066[red]"
    )
    path = tmp_path / "run.jsonl"
    with log.configure("info", file=path), log.fields(**{name: name}):
        _logger.info("e", "kernel %s", name)
    err = capsys.readouterr().err
    written = path.read_text()
    for text in (err, written):
        assert len(text.splitlines()) == 1
        assert set(text[:-1]) <= set(string.printable[:-5])
        assert "[red]" in text
    (record,) = _records(path)
    assert record["data"] == {name: name}


@pytest.mark.parametrize("name", ["a b=1 c", "a=1", ""])
def test_field_name_cannot_forge_another_field(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with log.configure("info"), log.fields(**{name: 2}):
        _logger.info("e", "text")
    assert capsys.readouterr().err.endswith(f': text "{name}"=2\n')


def test_traceback_is_only_in_the_file(
    capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("info", file=path):
        try:
            raise ValueError("bad\nvalue")
        except ValueError:
            _logger.info("e", "failed", exc_info=True)
    err = capsys.readouterr().err
    assert err.endswith("failed (ValueError: bad\\nvalue)\n")
    assert "Traceback" in _records(path)[0]["exc"]


def test_home_directory_is_shortened(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home" / "someone"
    home.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(home)
    monkeypatch.setenv("HOME", str(link))
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        _logger.info("e", "read %s", link / "a", real=home.resolve() / "b")
        _logger.info("e", "", home=link, other=f"{link}-2", inside=f"/x{link}")
        try:
            raise OSError(f"cannot read {link}/c")
        except OSError:
            _logger.info("e", "failed", exc_info=True)
    first, second, third = _records(path)
    assert (first["msg"], first["data"]["real"]) == ("read ~/a", "~/b")
    assert second["data"] == {
        "home": "~",
        "other": f"{link}-2",
        "inside": f"/x{link}",
    }
    assert "cannot read ~/c" in third["exc"]


@pytest.mark.parametrize("home", ["/", "", "relative"])
def test_unusable_home_directory_changes_nothing(
    home: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", home)
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        _logger.info("e", "/data/relative/run", note="relative")
    (record,) = _records(path)
    assert (record["msg"], record["data"]["note"]) == (
        "/data/relative/run",
        "relative",
    )


@pytest.mark.parametrize(
    ("msg", "args", "text"),
    [
        ("50% bad", (), "50% bad"),
        ("%s: %d steps", ("50%.sqlite", 3), "50%.sqlite: 3 steps"),
        ("%s", ("two\nlines \x1b[31m",), "two\\nlines \\x1b[31m"),
        ("%s", (_Unprintable(),), "%s (the arguments do not fit)"),
        ("%s", ("x" * 3000,), "x" * 2000 + "... [3000 characters]"),
    ],
)
def test_warn_raises_its_message_as_one_line(
    msg: str, args: tuple[object, ...], text: str
) -> None:
    with pytest.warns(log.CtaWarning) as caught:
        log.warn("e", msg, *args)
    assert [str(w.message) for w in caught] == [text]


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("two\nlines \x1b[31m", "two\\nlines \\x1b[31m"),
        (_Unprintable(), "<_Unprintable>"),
    ],
)
def test_warning_raised_without_warn_is_one_line_too(
    text: object, shown: str
) -> None:
    with pytest.warns(log.CtaWarning) as caught:
        warnings.warn(log.CtaWarning(text), stacklevel=1)
    assert [str(w.message) for w in caught] == [shown]


def test_warn_is_logged_even_if_python_hides_or_raises_it(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("debug", file=path), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with log.fields(group="a"):
            for _ in range(2):
                log.warn("slice.empty", "%s is empty", "t.json", rows=0)
        warnings.simplefilter("error")
        with pytest.raises(log.CtaWarning, match="last one"):
            log.warn("slice.empty", "last one")
    assert [
        (r["event"], r["level"], r["msg"], r["data"]) for r in _records(path)
    ] == [
        ("slice.empty", "warning", "t.json is empty", {"group": "a", "rows": 0})
    ] * 2 + [("slice.empty", "warning", "last one", {})]
    assert {r["src"].split(":")[0] for r in _records(path)} == {"test_log"}
    assert capsys.readouterr().err == ""


def test_warn_leaves_the_log_of_an_application_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.warns(log.CtaWarning):
        log.warn("e", "text")
    _logger.warning("e", "a record")
    assert caplog.messages == ["a record"]


def test_warn_names_the_requested_caller() -> None:
    def inner(stacklevel: int) -> None:
        log.warn("e", "text", stacklevel=stacklevel)

    with pytest.warns(log.CtaWarning) as caught:
        inner(1)
        inner(2)
    first_line = inner.__code__.co_firstlineno
    assert {w.filename for w in caught} == {__file__}
    assert [w.lineno - first_line for w in caught] == [1, 5]


def test_cta_warns_only_through_log_warn() -> None:
    package = pathlib.Path(cta.__file__).parent
    files = [
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call)
        and ast.unparse(call.func)
        in ("warnings.warn", "warnings.warn_explicit")
    ]
    assert files == ["log.py"]


def test_log_file_is_private_and_appended_to(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    for _ in range(2):
        with log.configure("off", file=str(path)) as session:
            assert session.file == path
            _logger.debug("e", "message")
    assert path.stat().st_mode & 0o777 == 0o600
    assert len({record["run"] for record in _records(path)}) == 2


def test_log_continues_on_a_new_line_after_a_cut_off_record(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text('{"v":1,"ts":"cut o')
    with log.configure("off", file=path):
        _logger.info("e", "next")
    cut_off, following = path.read_text().splitlines()
    assert cut_off == '{"v":1,"ts":"cut o'
    assert json.loads(following)["msg"] == "next"


def test_late_record_does_not_reopen_the_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        handlers = list(logging.getLogger("cta").handlers)
        _logger.info("e", "in time")
    before = len(os.listdir("/dev/fd"))
    late = logging.LogRecord("cta.x", logging.INFO, "", 1, "late", (), None)
    for handler in handlers:
        handler.handle(late)
    assert len(os.listdir("/dev/fd")) == before
    assert [record["msg"] for record in _records(path)] == ["in time"]


def test_closing_a_session_closes_its_file(tmp_path: pathlib.Path) -> None:
    before = len(os.listdir("/dev/fd"))
    with log.configure("off", file=tmp_path / "run.jsonl"):
        assert len(os.listdir("/dev/fd")) == before + 1
    assert len(os.listdir("/dev/fd")) == before


@pytest.mark.parametrize(
    "content",
    [b'{"traceEvents": []}', b'{"v":1,"name":"x"}\n', b"x", b"\x1f\x8b"],
)
def test_file_that_is_not_a_log_is_refused(
    content: bytes, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "trace.json"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="not a CTA log file"):
        log.configure("info", file=path)
    assert path.read_bytes() == content


def test_device_is_refused_as_a_log_file() -> None:
    with pytest.raises(ValueError, match="not a regular file"):
        log.configure("info", file=os.devnull)


def test_failing_log_file_is_reported_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def full(fd: int, data: bytes) -> int:
        raise OSError(28, "No space left on device")

    path = tmp_path / "run.jsonl"
    path.write_text('{"v":1,"ts":"cut o')
    monkeypatch.setattr(os, "write", full)
    with log.configure("off", file=path):
        _logger.info("e", "one")
        _logger.info("e", "two")
        monkeypatch.undo()
    err = capsys.readouterr().err
    assert err.startswith("warning: writing the log file failed: ")
    assert err.count("\n") == 1


def test_error_on_closing_the_log_file_is_reported(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    close = os.close

    def failing(fd: int) -> None:
        close(fd)
        raise OSError(5, "Input/output error")

    with log.configure("off", file=tmp_path / "run.jsonl"):
        monkeypatch.setattr(os, "close", failing)
    monkeypatch.undo()
    err = capsys.readouterr().err
    assert err.startswith("warning: writing the log file failed: ")
    assert err.count("\n") == 1


def test_partial_writes_are_completed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = os.write
    path = tmp_path / "run.jsonl"
    with log.configure("off", file=path):
        monkeypatch.setattr(os, "write", lambda fd, data: write(fd, data[:7]))
        _logger.info("e", "message")
        monkeypatch.undo()
    assert _records(path)[0]["msg"] == "message"


@pytest.mark.parametrize("closed", [True, False])
def test_unusable_stderr_only_ends_the_console_log(
    closed: bool,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "run.jsonl"
    stream = io.StringIO()
    stream.close()
    with log.configure("info", file=path):
        monkeypatch.setattr(sys, "stderr", stream if closed else None)
        _logger.info("e", "during")
        monkeypatch.undo()
        _logger.info("e", "after")
    assert [record["msg"] for record in _records(path)] == ["during", "after"]
    assert capsys.readouterr().err == ""


def test_log_file_survives_logging_shutdown(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    completed = _run_python(
        "import logging, sys\n"
        "from cta import log\n"
        "session = log.configure('off', file=sys.argv[1])\n"
        "logger = log.get_logger('cta.x')\n"
        "logger.info('e', 'before')\n"
        "logging.shutdown()\n"
        "logger.info('e', 'after')\n",
        str(path),
    )
    assert (completed.returncode, completed.stderr) == (0, "")
    assert [r["msg"] for r in _records(path)] == ["before", "after"]


def test_processes_can_share_a_log_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "run.jsonl"
    code = (
        "import sys\n"
        "from cta import log\n"
        "log.configure('off', file=sys.argv[1])\n"
        "for i in range(100):\n"
        "    log.get_logger('cta.x').info(\n"
        "        'e', '%d', i, long=['x' * 1500] * 40)\n"
    )
    workers = [
        subprocess.Popen([sys.executable, "-c", code, str(path)])
        for _ in range(4)
    ]
    assert [worker.wait(timeout=60) for worker in workers] == [0] * 4
    records = _records(path)
    assert len(records) == 400
    assert len({record["pid"] for record in records}) == 4


def test_empty_fields_are_only_in_the_file(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run.jsonl"
    with log.configure("info", file=path):
        _logger.info("site", "text", a=None, b=0)
    assert capsys.readouterr().err.endswith("text b=0\n")
    assert _records(path)[0]["data"] == {"a": None, "b": 0}


def test_a_process_without_a_session_has_no_settings() -> None:
    assert log.child_settings() is None


@pytest.mark.parametrize("spec", ["debug", "off,ingest=info"])
def test_a_joined_session_logs_like_its_parent(
    spec: str,
    tmp_path: pathlib.Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(log, "_STDERR", log._file_id(2))
    path = tmp_path / "run.jsonl"
    with log.configure(spec, file=path) as parent:
        settings = json.loads(json.dumps(log.child_settings()))
        _logger.info("parent", "text")
    printed = capfd.readouterr().err
    with log.joined_session(settings):
        _logger.info("child", "text")
        log.get_logger("cta.engine").info("other", "other")
    joined = capfd.readouterr().err.splitlines()
    assert joined[0].split(" ", 1)[1] == printed.strip().split(" ", 1)[1]
    assert len(joined) == (2 if spec == "debug" else 1)
    records = _records(path)
    assert [r["event"] for r in records] == ["parent", "child", "other"]
    assert {r["run"] for r in records} == {parent.run_id}


_JOINED = {"levels": {"cta": logging.DEBUG}, "file": None, "run": "r"}


@pytest.mark.parametrize("settings", [None, {"levels": 5}, _JOINED])
def test_a_joined_session_puts_everything_back(
    settings: object,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(log, "_STDERR", log._file_id(2))

    class _Record(logging.LogRecord):
        pass

    def state() -> list[object]:
        return [
            logging.root.manager.disable,
            _logger.std.disabled,
            logging.getLogRecordFactory(),
            signal.getsignal(signal.SIGPIPE),
        ]

    before = state()
    others = logging.StreamHandler()
    logging.getLogger().addHandler(others)
    logging.getLogger("cta").addHandler(others)
    try:
        logging.disable(logging.INFO)
        _logger.std.disabled = True
        logging.setLogRecordFactory(_Record)
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        changed = state()
        assert all(a != b for a, b in zip(before, changed, strict=True))
        with pytest.raises(KeyError), log.joined_session(settings):
            if settings is _JOINED:
                assert state()[:3] == [0, False, logging.LogRecord]
                assert state()[3] == signal.SIG_IGN
            else:
                assert state()[2:] == changed[2:]
            _logger.warning("site", "text")
            raise KeyError
        assert state() == changed
    finally:
        logging.getLogger().removeHandler(others)
        logging.getLogger("cta").removeHandler(others)
        logging.disable(before[0])  # type: ignore[arg-type]
        _logger.std.disabled = False
        logging.setLogRecordFactory(before[2])  # type: ignore[arg-type]
        signal.signal(signal.SIGPIPE, before[3])  # type: ignore[arg-type]
    assert capfd.readouterr().err.count("text") == (settings is _JOINED)


def test_a_joined_session_leaves_a_handler_from_c_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handlers = iter([None])
    monkeypatch.setattr(
        signal, "getsignal", lambda number: next(handlers, signal.SIG_IGN)
    )
    with log.joined_session(_JOINED):
        pass


def test_session_shows_loggers_that_dict_config_turned_off(
    capsys: pytest.CaptureFixture[str],
) -> None:
    completed = _run_python(
        "import logging, logging.config\n"
        "from cta import log\n"
        "logger = log.get_logger('cta.ingest.cache')\n"
        "logger.std.setLevel('ERROR')\n"
        "logging.config.dictConfig({'version': 1})\n"
        "with log.configure('debug'): logger.debug('site', 'shown')\n"
        "print(logger.std.disabled, logger.std.level)\n"
    )
    assert completed.stderr.endswith("shown\n")
    assert completed.stdout == "True 40\n"


def test_handler_of_the_application_cannot_fail_a_log_call() -> None:
    class _Fails(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            raise RuntimeError

    handler = _Fails()
    root = logging.getLogger("cta")
    root.addHandler(handler)
    try:
        with log.configure("debug"):
            _logger.info("site", "text")
            with _logger.span("site", "text"):
                pass
    finally:
        root.removeHandler(handler)


_NOTE_CALLS = ("note", "debug_note")
_RECORD_CALLS = {
    *("debug", "info", "warning", "warn", "span", "debug_span"),
    *_NOTE_CALLS,
}


def _log_calls(tree: ast.AST) -> Iterator[ast.Call]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = ast.unparse(node.func.value)
            is_note = owner == "cache" and node.func.attr in _NOTE_CALLS
            if owner.endswith(("_log", "_logger")) or owner == "log" or is_note:
                yield node


def test_log_calls_in_cta_follow_the_rules() -> None:
    package = pathlib.Path(cta.__file__).parent
    found = 0
    texts: list[str] = []
    for path in set(package.rglob("*.py")) - {package / "log.py"}:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for call in _log_calls(tree):
            found += 1
            where = f"{path.name}:{call.lineno}"
            for argument in call.args:
                assert not isinstance(argument, ast.JoinedStr), where
            assert isinstance(call.func, ast.Attribute)
            if call.func.attr not in _RECORD_CALLS:
                continue
            message = call.args[1]
            if isinstance(message, ast.Constant):
                texts.append(str(message.value))
                placeholders = re.findall(r"%[\d.]*[sdrf]", texts[-1])
                assert len(placeholders) == len(call.args) - 2, where
        for block in ast.walk(tree):
            if isinstance(block, ast.With) and any(
                isinstance(item.context_expr, ast.Call)
                and ast.unparse(item.context_expr.func).endswith(
                    (".span", ".debug_span", "log.fields")
                )
                for item in block.items
            ):
                inside = [type(n) for s in block.body for n in ast.walk(s)]
                assert ast.Yield not in inside, f"{path.name}:{block.lineno}"
                assert ast.YieldFrom not in inside, path.name
    assert found > 200
    assert len(texts) > 150
