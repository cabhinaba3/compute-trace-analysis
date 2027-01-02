"""Logging for CTA and its plugins: event loggers, timed spans and sessions.

A module logs through :func:`get_logger`. The records go to the standard
``cta`` logger, so an application that sets up :mod:`logging` receives them.
:func:`configure` opens a session that prints them on stderr and can write
them to a JSON lines file. Without either, nothing is printed.

A log call never raises, whatever the handlers do: it must not fail an
analysis or lose a capture.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import contextlib
import contextvars
import datetime
import fcntl
import functools
import itertools
import logging
import math
import numbers
import os
import pathlib
import re
import signal
import sys
import threading
import time
import types
from typing import Any, Final
import warnings

import orjson

# Version of the JSON lines keys. The names inside "data" are not part of it.
SCHEMA_VERSION: Final = 1

_ROOT: Final = "cta"
_EXTENSIONS: Final = "cta.ext"
_WARNINGS: Final = "cta.warnings"
_LEVELS: Final = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "off": logging.CRITICAL + 1,
}
# Only plugins (ext) can have capitals or other characters in their names.
_MODULE_RE: Final = re.compile(r"[a-z0-9_]+(\.[a-z0-9_]+)*|ext(\.[^\s.=]+)+")
# One value from a trace must not flood the log or break the JSON writer.
_MAX_TEXT: Final = 2_000
_MAX_TRACEBACK: Final = 20_000
_MAX_ITEMS: Final = 100
_MAX_DEPTH: Final = 4
_LOG_FILE_START: Final = re.compile(rb'\{"v":\d+,"ts":')
# Control characters, line separators and text direction overrides.
_UNSAFE_RE: Final = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)

_fields: contextvars.ContextVar[Mapping[str, object]] = contextvars.ContextVar(
    "cta_log_fields", default=types.MappingProxyType({})
)
_span_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "cta_log_span", default=None
)
_session_lock = threading.RLock()
_session: Session | None = None

logging.getLogger(_ROOT).addHandler(logging.NullHandler())


class CtaWarning(RuntimeWarning):
    """A warning from CTA itself, about a trace or an option.

    NumPy's warnings are RuntimeWarnings too, and Python attributes them to
    the file of CTA that called NumPy. This class tells them apart. Its text
    is one line without control characters, because names in it can come from
    a trace.
    """

    def __init__(self, text: object) -> None:
        """Cleans the text like that of a log record."""
        super().__init__(_one_line(str(_clean(text))))


class EventLogger:
    """Logs events with a stable name, a message and free-form fields.

    The event name, such as ``cache.hit``, is what tests and scripts match on,
    so the message can be reworded. Pass text from a trace as an argument or
    a field, never as part of ``msg``: a ``%`` in it would break the message.

    Attributes:
        std: The standard logger behind it.
    """

    __slots__ = ("std",)

    def __init__(self, std: logging.Logger) -> None:
        """Wraps a standard logger; use :func:`get_logger` instead."""
        self.std = std

    def is_enabled(self, level: int) -> bool:
        """Returns whether a record of this level would go anywhere."""
        return self.std.isEnabledFor(level)

    def debug(
        self,
        event: str,
        msg: str,
        /,
        *args: object,
        exc_info: bool | BaseException = False,
        **fields: object,
    ) -> None:
        """Logs a detail that only helps when looking for a cause."""
        self._emit(logging.DEBUG, event, msg, args, fields, exc_info=exc_info)

    def info(
        self,
        event: str,
        msg: str,
        /,
        *args: object,
        exc_info: bool | BaseException = False,
        **fields: object,
    ) -> None:
        """Logs a decision that explains a result."""
        self._emit(logging.INFO, event, msg, args, fields, exc_info=exc_info)

    def warning(
        self,
        event: str,
        msg: str,
        /,
        *args: object,
        exc_info: bool | BaseException = False,
        **fields: object,
    ) -> None:
        """Logs why a result is probably not what the user wanted."""
        self._emit(logging.WARNING, event, msg, args, fields, exc_info=exc_info)

    def span(
        self,
        event: str,
        msg: str,
        /,
        *args: object,
        **fields: object,
    ) -> Span:
        """Returns a context manager that logs how long its block took.

        It logs ``<event>.start`` at DEBUG on entry and ``event`` at INFO on
        exit, with ``dur_ms`` and, if the block raised, ``error``. Don't
        ``yield`` inside the block: the caller's records would get its id.

        Args:
            event: Name of the event.
            msg: The message, with ``%`` placeholders for ``args``.
            *args: Arguments of the message.
            **fields: Fields of both records.
        """
        return Span(self, logging.INFO, event, msg, args, fields)

    def debug_span(
        self,
        event: str,
        msg: str,
        /,
        *args: object,
        **fields: object,
    ) -> Span:
        """Returns a :meth:`span` that logs at DEBUG on exit too."""
        return Span(self, logging.DEBUG, event, msg, args, fields)

    def _emit(
        self,
        level: int,
        event: str,
        msg: str,
        args: tuple[object, ...],
        fields: Mapping[str, object],
        *,
        exc_info: bool | BaseException = False,
        span: Span | None = None,
    ) -> None:
        if not self.std.isEnabledFor(level):
            return
        session = _session
        # A handler or filter of the application can raise.
        with contextlib.suppress(Exception):
            self.std.log(
                level,
                msg,
                *args,
                exc_info=exc_info,
                stacklevel=3,
                extra={
                    "cta_event": event,
                    "cta_fields": {**_fields.get(), **fields},
                    "cta_run": session.run_id if session else None,
                    "cta_span": span.span_id if span else _span_id.get(),
                    "cta_parent": span.parent_id if span else None,
                },
            )


class Span:
    """A timed block, made by :meth:`EventLogger.span`.

    Attributes:
        span_id: Id that the records inside the block carry. None if the
            logger is off.
        parent_id: Id of the enclosing span, if there is one.
    """

    def __init__(
        self,
        logger: EventLogger,
        level: int,
        event: str,
        msg: str,
        args: tuple[object, ...],
        fields: Mapping[str, object],
    ) -> None:
        """Prepares the span; use :meth:`EventLogger.span` instead."""
        self.span_id: str | None = None
        self.parent_id: str | None = None
        self._logger = logger
        self._level = level
        self._event = event
        self._msg = msg
        self._args = args
        self._fields = dict(fields)
        self._start = 0.0

    def set(self, **fields: object) -> None:
        """Adds fields to the record that is logged on exit."""
        self._fields.update(fields)

    def __enter__(self) -> Span:
        """Starts the clock."""
        if self._logger.is_enabled(self._level):
            self.span_id = os.urandom(4).hex()
            self.parent_id = _span_id.get()
            _span_id.set(self.span_id)
            self._logger._emit(
                logging.DEBUG,
                f"{self._event}.start",
                self._msg,
                self._args,
                self._fields,
                span=self,
            )
            self._start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        """Logs the duration. An exception from the block is not caught."""
        if self.span_id is None:
            return
        self._fields["dur_ms"] = round(
            (time.perf_counter() - self._start) * 1e3, 3
        )
        if exc_type is not None:
            self._fields["error"] = exc_type.__name__
        # Not reset(token): that raises if a generator changed the context.
        _span_id.set(self.parent_id)
        self._logger._emit(
            self._level,
            self._event,
            self._msg,
            self._args,
            self._fields,
            span=self,
        )


class _Changes:
    """Settings that are changed for a while.

    One that somebody else has changed in the meantime keeps their value.
    """

    def __init__(self) -> None:
        self._undo: list[Callable[[], None]] = []

    def make(
        self, get: Callable[[], Any], put: Callable[[Any], object], value: Any
    ) -> None:
        before = get()

        def undo() -> None:
            if get() == value:
                put(before)

        put(value)
        self._undo.append(undo)

    def remove_handlers(self, logger: logging.Logger) -> None:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            self._undo.append(functools.partial(logger.addHandler, handler))

    def undo(self) -> None:
        while self._undo:
            self._undo.pop()()


def _cta_loggers() -> list[logging.Logger]:
    return [
        logger
        for name, logger in list(logging.root.manager.loggerDict.items())
        if isinstance(logger, logging.Logger)
        and f"{name}.".startswith(f"{_ROOT}.")
    ]


class Session:
    """Shows and stores CTA's records until it is closed.

    Made by :func:`configure`; also a context manager.

    Attributes:
        run_id: Id that every record of the session carries.
        file: The log file, if there is one.
        levels: What the session prints: the level of each logger name.
    """

    def __init__(
        self,
        handlers: tuple[_SafeHandler, ...],
        levels: Mapping[str, int],
        file: pathlib.Path | None,
        run_id: str,
    ) -> None:
        """Attaches the handlers; use :func:`configure` instead."""
        self.run_id = run_id
        self.file = file
        self.levels = levels
        self._handlers = handlers
        self._closed = False
        self._changes = _Changes()
        root = logging.getLogger(_ROOT)
        for handler in handlers:
            root.addHandler(handler)
        lowest = logging.DEBUG if file else min(levels.values())
        self._changes.make(lambda: root.level, root.setLevel, lowest)
        # Otherwise logging.basicConfig() would print every record again.
        self._change(root, "propagate", False)
        for logger in _cta_loggers():
            # logging.config turns off the loggers that exist already.
            self._change(logger, "disabled", False)
            if logger is not root:
                self._changes.make(
                    functools.partial(getattr, logger, "level"),
                    logger.setLevel,
                    logging.NOTSET,
                )

    def _change(self, logger: logging.Logger, name: str, value: bool) -> None:
        self._changes.make(
            functools.partial(getattr, logger, name),
            functools.partial(setattr, logger, name),
            value,
        )

    def close(self) -> None:
        """Removes the handlers and restores the ``cta`` logger."""
        global _session
        with _session_lock:
            if self._closed:
                return
            self._closed = True
            root = logging.getLogger(_ROOT)
            for handler in self._handlers:
                root.removeHandler(handler)
                handler.stop()
            self._changes.undo()
            if _session is self:
                _session = None

    def __enter__(self) -> Session:
        """Returns the session."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Closes the session."""
        self.close()


def get_logger(name: str) -> EventLogger:
    """Returns the event logger of a module.

    Args:
        name: The module's ``__name__``. A module outside CTA, such as
            ``my_package.cta_format``, logs as ``cta.ext.<name>``, so a
            session shows its records too.

    Returns:
        The logger.
    """
    if name != _ROOT and not name.startswith(f"{_ROOT}."):
        name = f"{_EXTENSIONS}.{name}"
    return EventLogger(logging.getLogger(name))


def current_fields() -> Mapping[str, object]:
    """Returns the fields that :func:`fields` adds at this point."""
    return _fields.get()


@contextlib.contextmanager
def fields(**values: object) -> Iterator[None]:
    """Adds fields to every record that is logged inside the block.

    A thread pool only keeps them for jobs that are submitted with
    ``contextvars.copy_context().run``. Don't ``yield`` inside the block: the
    caller's records would get the fields.

    Args:
        **values: The fields, such as ``group="baseline"``.

    Yields:
        Nothing.
    """
    outer = _fields.get()
    _fields.set({**outer, **values})
    try:
        yield
    finally:
        _fields.set(outer)


def warn(
    event: str,
    msg: str,
    /,
    *args: object,
    stacklevel: int = 1,
    **fields: object,
) -> None:
    """Raises a :class:`CtaWarning` and logs it if a session is open.

    Python decides whether the user sees it: it shows a text once and applies
    the user's filters. The log file gets it every time. ``-v`` does not print
    the record, because the warning is on stderr already. For the same reason
    nothing is logged without a session: an application that wants CTA's
    warnings in its own log calls :func:`logging.captureWarnings`.

    Args:
        event: Name of the event.
        msg: The message, with ``%`` placeholders for ``args``.
        *args: Arguments of the message.
        stacklevel: Which caller Python names as the source, as in
            :func:`warnings.warn`.
        **fields: Fields of the record.
    """
    if _session is not None:
        get_logger(_WARNINGS)._emit(logging.WARNING, event, msg, args, fields)
    record = logging.LogRecord("", logging.WARNING, "", 0, msg, args, None)
    warnings.warn(CtaWarning(_raw_message(record)), stacklevel=stacklevel + 1)


def storable(
    event: str,
    msg: str,
    args: tuple[object, ...],
    fields: Mapping[str, object],
) -> dict[str, Any]:
    """Returns a record's event, text and fields as JSON values.

    Args:
        event: Name of the event.
        msg: The message, with ``%`` placeholders for ``args``.
        args: Arguments of the message.
        fields: The fields.

    Returns:
        The ``"event"``, the text as ``"msg"`` and the fields as ``"data"``,
        cleaned and shortened like those of a log file.
    """
    record = logging.LogRecord("", logging.INFO, "", 0, msg, args, None)
    return {
        "event": _clean_text(event),
        "msg": _message(record),
        "data": _clean(fields),
    }


def parse_levels(spec: str) -> dict[str, int]:
    """Parses a level, or levels per module.

    Args:
        spec: ``"debug"``, or a list such as ``"info,ingest=debug"``, where
            ``ingest`` stands for ``cta.ingest`` and the modules in it. The
            levels are debug, info, warning and off. Without a level for
            everything else, that is warning. ``cta`` is everything.

    Returns:
        The level of each logger name, ``cta`` included.

    Raises:
        ValueError: The list is empty, or an item is not a level or
            ``module=level``.
    """
    levels = {_ROOT: logging.WARNING}
    items = [item.strip() for item in spec.split(",") if item.strip()]
    if not items:
        raise ValueError("The log level is empty.")
    for item in items:
        module, separator, level = item.rpartition("=")
        module = module.strip().removeprefix(f"{_ROOT}.")
        level = level.strip().lower()
        if level not in _LEVELS or (
            separator and not _MODULE_RE.fullmatch(module)
        ):
            raise ValueError(
                f"Unknown log level '{item}' (expected {', '.join(_LEVELS)}, "
                "or a module's level such as 'ingest=debug')."
            )
        name = _ROOT if module in ("", _ROOT) else f"{_ROOT}.{module}"
        levels[name] = _LEVELS[level]
    return levels


def configure(
    levels: str = "info", *, file: str | pathlib.Path | None = None
) -> Session:
    """Opens a session that prints CTA's records on stderr.

    Only one session is open at a time: opening another closes the first.
    While it is open, the records do not reach the handlers of the root
    logger, which would print them again.

    Args:
        levels: What to print, as in :func:`parse_levels`.
        file: A JSON lines file that gets every record down to DEBUG,
            whatever ``levels`` says. An existing log is appended to.

    Returns:
        The session. Close it, or use it in a ``with`` statement.

    Raises:
        ValueError: ``levels`` is invalid, or ``file`` is not a regular file
            or holds something other than a CTA log.
        OSError: ``file`` cannot be opened.
    """
    path = None if file is None else pathlib.Path(file).absolute()
    return _open_session(
        _ConsoleHandler(), parse_levels(levels), path, os.urandom(6).hex()
    )


def child_settings() -> dict[str, Any] | None:
    """Returns what a child process needs to log like the open session.

    Returns:
        JSON values for :func:`joined_session`, or None without a session.
    """
    session = _session
    if session is None:
        return None
    return {
        "levels": dict(session.levels),
        "file": str(session.file) if session.file else None,
        "run": session.run_id,
    }


@contextlib.contextmanager
def joined_session(settings: object) -> Iterator[None]:
    """Logs to the session of the parent process inside the block.

    This is for a process that CTA starts to run a user's program in. CTA
    must not disturb that program, so settings that are wrong or missing do
    not raise: nothing is logged then, also not to handlers the program has
    set up. With settings, what the program did to logging is undone for the
    block. What the block itself changes stays, such as the logging setup of a
    framework that it imports.

    Args:
        settings: What :func:`child_settings` returned in the parent.

    Yields:
        Nothing.
    """
    found = _read_settings(settings)
    changes = _Changes()
    if found is None:
        session = Session((), {_ROOT: _LEVELS["off"]}, None, "")
    else:
        _unblock(changes)
        session = _join(*found)
    try:
        yield
    finally:
        session.close()
        changes.undo()


def _read_settings(
    settings: object,
) -> tuple[dict[str, int], pathlib.Path | None, str] | None:
    """Returns the levels, the log file and the run id, or None."""
    if isinstance(settings, Mapping):
        with contextlib.suppress(Exception):
            levels = {str(k): int(v) for k, v in settings["levels"].items()}
            file = settings["file"]
            return (
                {_ROOT: levels[_ROOT], **levels},
                None if file is None else pathlib.Path(file),
                str(settings["run"]),
            )
    return None


def _join(
    levels: Mapping[str, int], path: pathlib.Path | None, run_id: str
) -> Session:
    console = _DescriptorHandler()
    try:
        return _open_session(console, levels, path, run_id)
    except (OSError, ValueError) as exc:
        with contextlib.suppress(OSError):
            _write_to_stderr(
                _one_line(f"warning: the log file is not used: {exc}")
            )
        return _open_session(console, levels, None, run_id)


def _unblock(changes: _Changes) -> None:
    """Lifts what a program did that would stop CTA's records or its exit."""
    # By default, a reader of stderr that has gone kills the process. Python
    # can't put back a handler that it did not install (None).
    if signal.getsignal(signal.SIGPIPE) is not None:
        with contextlib.suppress(ValueError):
            changes.make(
                lambda: signal.getsignal(signal.SIGPIPE),
                lambda handler: signal.signal(signal.SIGPIPE, handler),
                signal.SIG_IGN,
            )
    changes.make(
        lambda: logging.root.manager.disable, logging.disable, logging.NOTSET
    )
    changes.make(
        logging.getLogRecordFactory,
        logging.setLogRecordFactory,
        logging.LogRecord,
    )
    for logger in _cta_loggers():
        changes.remove_handlers(logger)


def _open_session(
    console: _SafeHandler,
    levels: Mapping[str, int],
    path: pathlib.Path | None,
    run_id: str,
) -> Session:
    global _session
    console.setFormatter(_TextFormatter())
    console.addFilter(_LevelFilter(levels))
    console.addFilter(lambda record: record.name != _WARNINGS)
    handlers: tuple[_SafeHandler, ...] = (console,)
    if path is not None:
        file_handler = _FileHandler(path)
        file_handler.setFormatter(_JsonFormatter())
        handlers = (console, file_handler)
    with _session_lock:
        if _session is not None:
            _session.close()
        _session = Session(handlers, levels, path, run_id)
        return _session


class _LevelFilter(logging.Filter):
    """Applies the level of the closest parent module to a record."""

    def __init__(self, level_by_name: Mapping[str, int]) -> None:
        super().__init__()
        self._levels = sorted(
            level_by_name.items(), key=lambda item: -len(item[0])
        )

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= next(
            level
            for name, level in self._levels
            if f"{record.name}.".startswith(f"{name}.")
        )


class _SafeHandler(logging.Handler):
    """Writes lines, and turns itself off once that fails."""

    def __init__(self) -> None:
        super().__init__()
        self._stopped = False

    def emit(self, record: logging.LogRecord) -> None:
        if self._stopped:
            return
        try:
            self._write(self._line(record))
        except Exception as exc:
            self._stopped = True
            self._report(exc)

    def stop(self) -> None:
        """Closes the handler for good, also for a record on its way."""
        self.acquire()
        try:
            self._stopped = True
            self.close()
        finally:
            self.release()

    def _line(self, record: logging.LogRecord) -> str:
        try:
            return self.format(record)
        except Exception as exc:
            return self.format(_placeholder(record, exc))

    def _write(self, line: str) -> None:
        raise NotImplementedError

    def _report(self, exc: Exception) -> None:
        """Tells the user that the log ends here, if there is a way to."""


class _ConsoleHandler(_SafeHandler):
    """Writes to whatever ``sys.stderr`` is when a record arrives."""

    def _write(self, line: str) -> None:
        sys.stderr.write(f"{line}\n")


class _DescriptorHandler(_SafeHandler):
    """Writes to stderr past ``sys.stderr``, which a program can replace.

    Text that stays in the buffer of ``sys.stderr`` because its reader has
    gone would also turn the exit code of the process into 120.
    """

    def _write(self, line: str) -> None:
        _write_to_stderr(line)


class _FileHandler(_SafeHandler):
    """Appends each record with one write, so processes can share a file."""

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__()
        self._path = path
        self._fd: int | None = _open_log_file(path)

    def close(self) -> None:
        self.acquire()
        try:
            fd, self._fd = self._fd, None
            if fd is not None:
                os.close(fd)
        except OSError as exc:
            self._report(exc)
        finally:
            self.release()
        super().close()

    def _write(self, line: str) -> None:
        # logging.shutdown() in a profiled script closes every handler.
        if self._fd is None:
            self._fd = _open_log_file(self._path)
        _write_all(self._fd, line)

    def _report(self, exc: Exception) -> None:
        with contextlib.suppress(Exception):
            sys.stderr.write(f"warning: writing the log file failed: {exc}\n")


class _TextFormatter(logging.Formatter):
    """Formats a record as one line, whatever characters it contains."""

    def format(self, record: logging.LogRecord) -> str:
        clock = datetime.datetime.fromtimestamp(record.created)
        source = _encodable(record.name).removeprefix(f"{_ROOT}.")
        parts = [
            f"{clock:%H:%M:%S}.{int(record.msecs):03d}",
            f"{record.levelname:<7}",
            f"{source}: {_message(record)}",
        ]
        for name, value in getattr(record, "cta_fields", {}).items():
            if value is not None:
                parts.append(f"{_field_text(name)}={_field_text(value)}")
        if record.exc_info and record.exc_info[1] is not None:
            exc = record.exc_info[1]
            parts.append(f"({type(exc).__name__}: {_clean(exc)})")
        return _one_line(" ".join(parts))


class _JsonFormatter(logging.Formatter):
    """Formats a record as one JSON object that strict readers accept."""

    def format(self, record: logging.LogRecord) -> str:
        document: dict[str, Any] = {
            "v": SCHEMA_VERSION,
            "ts": datetime.datetime.fromtimestamp(
                record.created, datetime.UTC
            ).isoformat(timespec="microseconds"),
            "level": record.levelname.lower(),
            "logger": _encodable(record.name),
            "event": _clean(getattr(record, "cta_event", None)),
            "msg": _message(record),
            "run": getattr(record, "cta_run", None),
            "span": getattr(record, "cta_span", None),
            "parent": getattr(record, "cta_parent", None),
            "pid": record.process,
            "thread": _clean(record.threadName),
            "src": _encodable(f"{record.module}:{record.lineno}"),
            "data": _clean(getattr(record, "cta_fields", {})),
        }
        if record.exc_info and record.exc_info[1] is not None:
            text = _shorten_home(self.formatException(record.exc_info))
            document["exc"] = _encodable(text[-_MAX_TRACEBACK:])
        # Some readers also end a line at the characters that JSON allows.
        return _UNSAFE_RE.sub(
            lambda match: f"\\u{ord(match[0]):04x}",
            orjson.dumps(document).decode(),
        )


def _file_id(fd: int) -> tuple[int, int] | None:
    try:
        status = os.fstat(fd)
    except OSError:
        return None
    return status.st_dev, status.st_ino


_STDERR: Final = _file_id(2)


def _write_to_stderr(line: str) -> None:
    """Writes to descriptor 2 if it is still what the process started with.

    Once stderr is closed, the next file that the program opens gets the
    descriptor.

    Raises:
        OSError: The line can't be written, or stderr is closed.
    """
    if _STDERR is None or _file_id(2) != _STDERR:
        raise OSError("stderr is closed")
    _write_all(2, line)


def _write_all(fd: int, line: str) -> None:
    data = f"{line}\n".encode()
    while data:
        data = data[os.write(fd, data) :]


def _open_log_file(path: pathlib.Path) -> int:
    """Opens a new file or an existing CTA log for appending.

    Raises:
        ValueError: The path is a folder or device, or the file holds
            something else, such as a trace.
        OSError: The file cannot be opened.
    """
    if path.exists() and not path.is_file():
        raise ValueError(f"The log file '{path}' is not a regular file.")
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    if fd <= 2:
        # Native code writes to 1 and 2 even if they were closed before.
        low, fd = fd, fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
        os.close(low)
    start = os.pread(fd, 64, 0)
    if start and not _LOG_FILE_START.match(start):
        os.close(fd)
        raise ValueError(f"'{path}' exists and is not a CTA log file.")
    size = os.fstat(fd).st_size
    if size and os.pread(fd, 1, size - 1) != b"\n":
        # A full disk can cut the last line short.
        with contextlib.suppress(OSError):
            os.write(fd, b"\n")
    return fd


def _placeholder(
    record: logging.LogRecord, exc: Exception
) -> logging.LogRecord:
    """Returns what is logged for a record that can't be formatted."""
    return logging.makeLogRecord(
        {
            "name": record.name,
            "levelno": record.levelno,
            "levelname": record.levelname,
            "module": record.module,
            "lineno": record.lineno,
            "msg": "a record could not be formatted (%s)",
            "args": (type(exc).__name__,),
            "cta_event": "log.unformatted",
        }
    )


def _one_line(text: str) -> str:
    return _UNSAFE_RE.sub(
        lambda match: match[0].encode("unicode_escape").decode(), text
    )


def _message(record: logging.LogRecord) -> str:
    return _clean_text(_raw_message(record))


def _raw_message(record: logging.LogRecord) -> str:
    try:
        return record.getMessage()
    except Exception:
        return f"{record.msg} (the arguments do not fit)"


def _field_text(value: object) -> str:
    cleaned = _clean(value)
    if isinstance(cleaned, str) and re.fullmatch(r"[^\s\"=]+", cleaned):
        return cleaned
    return orjson.dumps(cleaned).decode()


def _clean(value: object, depth: int = 0) -> Any:
    """Returns a value in a form that every JSON reader accepts."""
    try:
        return _convert(value, depth)
    except Exception:
        return f"<{type(value).__name__}>"


def _convert(value: object, depth: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        number = int(value)
        return number if -(2**63) <= number < 2**63 else _clean_text(number)
    if isinstance(value, numbers.Real):
        real = float(value)
        return real if math.isfinite(real) else str(real)
    if depth < _MAX_DEPTH and isinstance(value, Mapping):
        cleaned = {
            _clean_text(key): _clean(item, depth + 1)
            for key, item in itertools.islice(value.items(), _MAX_ITEMS)
        }
        if len(value) > _MAX_ITEMS:
            cleaned["..."] = f"{len(value) - _MAX_ITEMS} more"
        return cleaned
    if depth < _MAX_DEPTH and isinstance(value, (list, tuple, set, frozenset)):
        items = [
            _clean(item, depth + 1)
            for item in itertools.islice(value, _MAX_ITEMS)
        ]
        if len(value) > _MAX_ITEMS:
            items.append(f"... {len(value) - _MAX_ITEMS} more")
        return items
    return _clean_text(value)


def _clean_text(value: object) -> str:
    text = _shorten_home(str(value))
    if len(text) > _MAX_TEXT:
        text = f"{text[:_MAX_TEXT]}... [{len(text)} characters]"
    return _encodable(text)


def _encodable(text: str) -> str:
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _shorten_home(text: str) -> str:
    pattern = _home_pattern(os.path.expanduser("~"))
    return pattern.sub("~", text) if pattern else text


@functools.lru_cache(maxsize=8)
def _home_pattern(home: str) -> re.Pattern[str] | None:
    """Matches the home directory, also as its symlinks resolve."""
    homes = {home.rstrip("/"), os.path.realpath(home).rstrip("/")}
    names = "|".join(re.escape(name) for name in homes if len(name) > 1)
    if not os.path.isabs(home) or not names:
        return None
    return re.compile(rf"(?<![\w./-])(?:{names})(?![\w.-])")
