"""Subprocess helper that runs a Python command under an in-process profiler.

Invoked internally by in-process profilers (such as ``kineto``, ``jax`` and
``chakra``) when launched from ``cta profile <profiler> -- python ...``.
The helper runs ``profiler.start`` -> target script/module -> ``profiler.stop``
so raw trace files are written into the parent's ``raw_dir`` for conversion.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import pathlib
import platform
import re
import runpy
import sys
import time
from typing import Any

from cta import log
from cta import plugins
from cta.profiling import base
from cta.profiling import recorder as recorder_mod

# Not __name__, which is "__main__" in the process of the program.
_log = log.get_logger("cta.profiling._inproc_runner")

# "-m"/"-c", possibly bundled with valueless flags and with an attached value.
_TARGET_FLAG_RE = re.compile(r"-([bBdEiIOPqsSuvx]*)([mc])(.*)", re.DOTALL)
_FLAGS_WITH_VALUE = ("-W", "-X", "--check-hash-based-pycs")


def is_python_executable(exe: str) -> bool:
    """Returns whether ``exe`` names a Python interpreter."""
    stem = pathlib.Path(exe).name.lower()
    return stem == "python" or stem.startswith("python3")


def split_python_target(
    command: Sequence[str],
) -> tuple[str, list[str], list[str]]:
    """Splits a Python command into interpreter, its flags and the target.

    Args:
        command: Command argv such as ``["python", "-u", "train.py"]`` or
            ``["train.py", "--bs", "8"]``.

    Returns:
        ``(python_executable, interpreter_flags, target_args)``, where
        ``target_args`` starts with a script, ``-m`` or ``-c``.

    Raises:
        ValueError: The command is not a Python invocation or script.
    """
    if not command:
        raise ValueError("Empty command provided.")
    first = command[0]
    if not is_python_executable(first):
        if first.endswith(".py"):
            _log.info(
                "profile.own_python",
                "the command is a .py file, so the Python of cta runs it",
            )
            return sys.executable, [], list(command)
        raise ValueError(
            f"Command {first!r} is not a Python interpreter or .py script. "
            "Pass 'python <script.py>' or use 'with cta.profile(...):' "
            "directly."
        )
    flags: list[str] = []
    rest = list(command[1:])
    while rest and rest[0].startswith("-"):
        match = _TARGET_FLAG_RE.fullmatch(rest[0])
        if match:
            bundled, kind, value = match.groups()
            if bundled:
                flags.append(f"-{bundled}")
            rest[0:1] = [f"-{kind}", *([value] if value else [])]
            break
        flag = rest.pop(0)
        flags.append(flag)
        if flag in _FLAGS_WITH_VALUE and rest:
            flags.append(rest.pop(0))
    if not rest or (rest[0] in ("-m", "-c") and len(rest) < 2):
        raise ValueError(
            f"Expected a Python script, '-m module', or '-c code' after "
            f"{first!r}."
        )
    return first, flags, rest


def build_inproc_command(
    profiler_name: str, command: Sequence[str], ctx: base.ProfilerContext
) -> list[str]:
    """Builds the argv invoking this helper module for ``command``."""
    python_exe, flags, target_args = split_python_target(command)
    payload = json.dumps(
        {
            "profiler": profiler_name,
            "raw_dir": str(ctx.raw_dir),
            "tables_dir": str(ctx.tables_dir),
            "options": dict(ctx.options),
            "profiler_args": list(ctx.profiler_args),
            "keep_raw": ctx.keep_raw,
            "label": ctx.label,
            "log": log.child_settings(),
        }
    )
    return [
        python_exe,
        *flags,
        "-m",
        "cta.profiling._inproc_runner",
        payload,
        "--",
        *target_args,
    ]


def _run_python_target(target_args: list[str]) -> None:
    """Executes ``script.py``, ``-m module`` or ``-c code`` in this process."""
    if not target_args:
        raise ValueError("No Python target provided.")
    if target_args[0] == "-m":
        if len(target_args) < 2:
            raise ValueError("Expected module name after '-m'.")
        module_name = target_args[1]
        sys.argv = [module_name, *target_args[2:]]
        runpy.run_module(module_name, run_name="__main__", alter_sys=True)
        return
    if target_args[0] == "-c":
        if len(target_args) < 2:
            raise ValueError("Expected Python code after '-c'.")
        code = target_args[1]
        sys.argv = ["-c", *target_args[2:]]
        namespace: dict[str, Any] = {"__name__": "__main__"}
        exec(compile(code, "<string>", "exec"), namespace)
        return
    script = target_args[0]
    script_dir = str(pathlib.Path(script).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = list(target_args)
    runpy.run_path(script, run_name="__main__")


def _stop(
    profiler: plugins.Profiler,
    state: Any,
    ctx: base.ProfilerContext,
    log_settings: object,
    exit_code: int,
) -> None:
    """Stops the profiler, and only then logs how the program ended.

    A log line before the capture is written could lose it, for example if the
    reader of stderr has gone.
    """
    program_error = sys.exception()
    stop_error: BaseException | None = None
    start = time.perf_counter()
    try:
        profiler.stop(state, ctx)  # type: ignore[attr-defined]
    except BaseException as exc:
        stop_error = exc
        raise
    finally:
        seconds = time.perf_counter() - start
        with (
            log.joined_session(log_settings),
            log.fields(**base.rank_fields()),
        ):
            # Only the type: the text can hold arguments of the program.
            _log.info(
                "inproc.end",
                "the program ended",
                exit_code=exit_code if program_error is None else None,
                program_error=_type_name(program_error),
                stop_error=_type_name(stop_error),
                stop_ms=round(seconds * 1e3, 3),
            )


def _type_name(exc: BaseException | None) -> str | None:
    return None if exc is None else type(exc).__name__


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point invoked by ``python -m cta.profiling._inproc_runner``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 3 or args[1] != "--":
        sys.stderr.write(
            "usage: python -m cta.profiling._inproc_runner <json> -- <target>\n"
        )
        return 2
    config = json.loads(args[0])
    target_args = args[2:]
    log_settings = config.get("log")
    ctx = base.ProfilerContext(
        raw_dir=pathlib.Path(config["raw_dir"]),
        tables_dir=pathlib.Path(config["tables_dir"]),
        options=config.get("options", {}),
        profiler_args=tuple(config.get("profiler_args", ())),
        recorder=recorder_mod.TraceRecorder(),
        keep_raw=bool(config.get("keep_raw", False)),
        label=str(config.get("label", "")),
    )
    # The session is closed while the program runs, so that the program finds
    # logging as it would without CTA.
    with (
        log.joined_session(log_settings),
        log.fields(**base.rank_fields()),
        _log.span(
            "inproc.begin",
            "starting %s in the process of the program",
            config["profiler"],
            python=platform.python_version(),
        ),
    ):
        profiler = plugins.PROFILERS[config["profiler"]]
        state = profiler.start(ctx)  # type: ignore[attr-defined]
    exit_code = 0
    try:
        _run_python_target(target_args)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            exit_code = exc.code
        elif exc.code is not None:
            sys.stderr.write(f"{exc.code}\n")
            exit_code = 1
    finally:
        _stop(profiler, state, ctx, log_settings, exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
