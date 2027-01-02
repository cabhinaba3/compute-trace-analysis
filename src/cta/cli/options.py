"""The logging options, which ``cta`` and each of its commands take."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import dataclasses
import functools
import inspect
import os
import pathlib
import platform
import sys
import time
from typing import Annotated, Any

import typer
from typer import core

import cta
from cta import log
from cta.cli import output

_log = log.get_logger(__name__)
_ENV_VAR = "CTA_LOG"
_PANEL = "Logging"
_NAMES = ("verbose", "log_level", "log_file")

Verbose = Annotated[
    int,
    typer.Option(
        "--verbose",
        "-v",
        count=True,
        show_default=False,
        rich_help_panel=_PANEL,
        help="Show on stderr what CTA does; -vv shows every detail.",
    ),
]
LogLevel = Annotated[
    str | None,
    typer.Option(
        "--log-level",
        rich_help_panel=_PANEL,
        help="What to show on stderr: debug, info, warning or off, also per "
        "module, as in 'info,ingest=debug'. The CTA_LOG variable sets the "
        "default.",
    ),
]
LogFile = Annotated[
    pathlib.Path | None,
    typer.Option(
        "--log-file",
        rich_help_panel=_PANEL,
        help="Append every detail to this file, one JSON object per line. It "
        "can contain paths and names from your traces.",
    ),
]


@dataclasses.dataclass(frozen=True)
class LogOptions:
    """The logging options given before or after a command's name."""

    verbose: int = 0
    level: str | None = None
    file: pathlib.Path | None = None

    def spec(self) -> str | None:
        """Returns the levels for stderr, or None if no option sets them."""
        parts = [self.level] if self.level is not None else []
        if self.verbose:
            parts.insert(0, "info" if self.verbose == 1 else "debug")
        return ",".join(parts) if parts else None


class ProgramCommand(core.TyperCommand):
    """A command whose first argument is followed by a program to run.

    Without ``--`` before the program, Typer gives CTA every option it knows,
    wherever it stands. The program would run without its own ``-v`` and
    nothing would say so.
    """

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        """Refuses a logging option after the program without ``--``."""
        program = self._after_options(ctx, self._after_options(ctx, args)[1:])
        given = self.make_parser(ctx).parse_args(program)[0]
        misplaced = [
            "/".join(param.opts)
            for param in self.params
            if param.name in _NAMES and param.name in given
        ]
        if misplaced and not ctx.resilient_parsing:
            ctx.fail(
                f"{' and '.join(misplaced)} after the program: put '--' "
                "before the program if the program should get it, or move it "
                "before the program if cta should."
            )
        return super().parse_args(ctx, args)

    def _after_options(self, ctx: Any, args: list[str]) -> list[str]:
        """Returns what follows the leading options; nothing after ``--``."""
        parser = self.make_parser(ctx)
        parser.allow_interspersed_args = False
        values = parser.parse_args(list(args))[0]
        found = [
            values.get(param.name)
            for param in self.params
            if param.param_type_name == "argument"
        ]
        count = sum(
            len(value) if isinstance(value, (list, tuple)) else 1
            for value in found
            if isinstance(value, (list, tuple, str))
        )
        start = len(args) - count
        return [] if "--" in args[max(start - 1, 0) : start] else args[start:]


def collect(
    ctx: typer.Context,
    verbose: Verbose = 0,
    log_level: LogLevel = None,
    log_file: LogFile = None,
) -> LogOptions:
    """Adds the options after one command name to those given before it.

    Args:
        ctx: The context of the command or group that takes the options.
        verbose: How often ``-v`` was given; counts add up.
        log_level: Replaces a level given earlier.
        log_file: Replaces a file given earlier.

    Returns:
        All logging options so far.
    """
    root = ctx.find_root()
    before = root.obj if isinstance(root.obj, LogOptions) else LogOptions()
    root.obj = LogOptions(
        verbose=before.verbose + verbose,
        level=before.level if log_level is None else log_level,
        file=log_file or before.file,
    )
    return root.obj


def logged(
    command: Callable[..., None], *, runs_program: bool = False
) -> Callable[..., None]:
    """Adds the logging options to a command and logs its run.

    With or without the options, CTA's warnings are printed as one line each.

    Args:
        command: The command function. It does not get the options itself.
        runs_program: Whether the command runs a program of the user. The
            text of an error or warning can then hold the program's
            arguments, so only the type is logged. The log file must be
            outside ``--out-dir``, which has to be empty.

    Returns:
        The function to register with Typer.
    """
    signature = inspect.signature(command, eval_str=True)

    @functools.wraps(command)
    def run(
        *,
        ctx: typer.Context,
        verbose: int,
        log_level: str | None,
        log_file: pathlib.Path | None,
        **arguments: Any,
    ) -> None:
        options = collect(ctx, verbose, log_level, log_file)
        out_dir = arguments["out_dir"] if runs_program else None
        session = _open_session(options, out_dir)
        with output.warnings_as_lines(log_text=not runs_program):
            if session is None:
                command(**arguments)
                return
            with session, _logged_run(ctx, name_errors_only=runs_program):
                command(**arguments)

    added = {
        "ctx": (typer.Context, inspect.Parameter.empty),
        "verbose": (Verbose, 0),
        "log_level": (LogLevel, None),
        "log_file": (LogFile, None),
    }
    parameters = [
        *signature.parameters.values(),
        *(
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=annotation,
            )
            for name, (annotation, default) in added.items()
        ),
    ]
    # Typer reads both to build the options.
    run.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=parameters
    )
    run.__annotations__ = {
        parameter.name: parameter.annotation for parameter in parameters
    }
    return run


def _open_session(
    options: LogOptions, out_dir: pathlib.Path | None
) -> log.Session | None:
    """Opens the log session that the options or ``CTA_LOG`` ask for.

    Raises:
        typer.BadParameter: The level is unknown or the file can't be used.
    """
    spec = options.spec()
    if spec is not None:
        try:
            log.parse_levels(spec)
        except ValueError as exc:
            raise typer.BadParameter(
                str(exc), param_hint="--log-level"
            ) from exc
    else:
        spec = _spec_from_environment()
    if spec is None and options.file is None:
        return None
    try:
        _check_outside(options.file, out_dir)
        return log.configure(spec or "off", file=options.file)
    except OSError as exc:
        raise typer.BadParameter(
            f"Cannot open '{options.file}': {exc.strerror}",
            param_hint="--log-file",
        ) from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--log-file") from exc


def _spec_from_environment() -> str | None:
    spec = os.environ.get(_ENV_VAR, "").strip()
    if not spec:
        return None
    try:
        log.parse_levels(spec)
    except ValueError as exc:
        output.print_warning("cli.env_ignored", f"{_ENV_VAR} is ignored. {exc}")
        return None
    return spec


def _check_outside(
    file: pathlib.Path | None, out_dir: pathlib.Path | None
) -> None:
    if file is None or out_dir is None:
        return
    if file.resolve().is_relative_to(out_dir.resolve()):
        raise ValueError(
            f"'{file}' is inside --out-dir, which has to be empty."
        )


@contextlib.contextmanager
def _logged_run(
    ctx: typer.Context, *, name_errors_only: bool
) -> Iterator[None]:
    """Logs the start and the end of a command, and the error it hit."""
    name = _command_name(ctx)
    _log.info(
        "run.start",
        "cta %s %s",
        cta.__version__,
        name,
        python=platform.python_version(),
        polars=_installed_version("polars"),
        numpy=_installed_version("numpy"),
        system=f"{platform.system()} {platform.machine()}",
    )
    start = time.perf_counter()
    exit_code = 0
    try:
        yield
    except BaseException as exc:
        exit_code = _exit_code(exc)
        is_exit = isinstance(exc, (typer.Exit, SystemExit))
        error = exc.__cause__ if is_exit else exc
        if error is not None and name_errors_only:
            _log.debug("run.error", "%s", type(error).__name__)
        elif error is not None:
            _log.debug("run.error", "the command failed", exc_info=error)
        raise
    finally:
        _log.info(
            "run.end",
            "cta %s ended with exit code %d",
            name,
            exit_code,
            dur_ms=round(1e3 * (time.perf_counter() - start), 3),
        )
        _drop_unread_stderr()


def _exit_code(exc: BaseException) -> int:
    """Returns the exit code of a process that ends with this exception."""
    if isinstance(exc, KeyboardInterrupt):
        return 130
    if not isinstance(exc, SystemExit):
        return getattr(exc, "exit_code", 1)
    if exc.code is None:
        return 0
    return exc.code if isinstance(exc.code, int) else 1


def _installed_version(package: str) -> str:
    from importlib import metadata

    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "unknown"


def _command_name(ctx: typer.Context) -> str:
    names: list[str] = []
    while ctx.parent is not None:
        names.insert(0, ctx.info_name or "")
        ctx = ctx.parent  # type: ignore[assignment]
    return " ".join(names)


def _drop_unread_stderr() -> None:
    """Keeps a reader of stderr that has gone from changing the exit code.

    Python flushes stderr again when it exits, and turns an error there into
    exit code 120.
    """
    try:
        if sys.stderr is not None:
            sys.stderr.flush()
    except BrokenPipeError:
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, sys.stderr.fileno())
        os.close(null)
    except (OSError, ValueError):
        pass
