"""Core profiling orchestrator: ``profile()`` context manager and CLI runner."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import itertools
import logging
import pathlib
import re
import subprocess
import tempfile
import time
from typing import Any

import polars as pl

from cta import log
from cta import plugins
from cta.ingest import discovery
from cta.profiling import base
from cta.profiling import bundle as bundle_mod
from cta.profiling import recorder as recorder_mod

_log = log.get_logger(__name__)


def resolve_profiler(
    profiler: str | plugins.Profiler,
) -> plugins.Profiler:
    """Resolves a profiler name from ``cta.plugins.PROFILERS`` or returns it."""
    if isinstance(profiler, str):
        return plugins.PROFILERS[profiler]
    return profiler


def _profiler_name(profiler: plugins.Profiler) -> str:
    """Returns a display name for a registered or ad-hoc profiler instance."""
    return getattr(profiler, "name", None) or type(profiler).__name__


def _profiler_modes(profiler: plugins.Profiler) -> tuple[str, ...]:
    """Returns the execution modes supported by ``profiler``."""
    modes = getattr(profiler, "modes", None)
    if modes:
        return tuple(modes)
    inferred: list[str] = []
    if hasattr(profiler, "build_command"):
        inferred.append("subprocess")
    if hasattr(profiler, "start") and hasattr(profiler, "stop"):
        inferred.append("inprocess")
    return tuple(inferred)


def _merge_tables(
    primary_tables: Mapping[str, base.TableOutput],
    recorder_tables: Mapping[str, base.TableOutput],
    sidecar_tables: Mapping[str, base.TableOutput],
) -> dict[str, base.TableOutput]:
    """Merges primary, recorder and sidecar tables without losing data."""
    merged: dict[str, base.TableOutput] = dict(primary_tables)
    for source, tables in (
        ("recorder", recorder_tables),
        ("sidecar", sidecar_tables),
    ):
        dropped = [
            name
            for name, value in tables.items()
            if name in merged and not _is_same_table(value, merged[name])
        ]
        if dropped:
            _log.info(
                "profile.tables_dropped",
                "tables of the %s are left out, because there are others of "
                "the same name",
                source,
                tables=dropped,
            )
        merged = {**tables, **merged}
    return merged


def _is_same_table(a: base.TableOutput, b: base.TableOutput) -> bool:
    """Returns whether a profiler returned the recorder's table as its own."""
    if not isinstance(a, pl.DataFrame) or not isinstance(b, pl.DataFrame):
        return a is b
    return a.schema == b.schema and a.equals(b)


def _convert(
    primary: plugins.Profiler,
    primary_ctx: base.ProfilerContext,
    sidecar: plugins.Profiler | None,
    sidecar_ctx: base.ProfilerContext | None,
    sidecar_state: Any,
    *primary_state: Any,
) -> dict[str, base.TableOutput]:
    """Returns the tables of both profilers and the recorder."""
    with _log.span("profile.convert", "converting the capture to tables"):
        primary_tables = primary.convert(primary_ctx, *primary_state)  # type: ignore[attr-defined]
        sidecar_tables: Mapping[str, base.TableOutput] = {}
        if sidecar is not None and sidecar_ctx is not None:
            sidecar_tables = sidecar.convert(sidecar_ctx, sidecar_state)  # type: ignore[attr-defined]
        return _merge_tables(
            base.tag_rank(primary_tables),
            base.tag_rank(primary_ctx.recorder.to_tables()),
            base.tag_rank(sidecar_tables),
        )


def _stop_after_error(
    profiler: plugins.Profiler, state: Any, ctx: base.ProfilerContext
) -> None:
    """Stops a profiler. A second error must not hide the first."""
    try:
        profiler.stop(state, ctx)  # type: ignore[attr-defined]
    except Exception as exc:
        _log_dropped_error(profiler, exc)


def _log_dropped_error(profiler: plugins.Profiler, exc: BaseException) -> None:
    _log.debug(
        "profile.error_dropped",
        "%s failed to stop too; only the first error is raised",
        _profiler_name(profiler),
        error=type(exc).__name__,
    )


def _log_setup(
    primary: plugins.Profiler,
    ctx: base.ProfilerContext,
    sidecar: plugins.Profiler | None,
    sidecar_options: Mapping[str, Any],
    out_dir: pathlib.Path,
    mode: str,
    command: Sequence[str] | None = None,
) -> None:
    """Logs what is about to run, without the arguments of the program."""
    _log.info(
        "profile.setup",
        "profiling with %s",
        _profiler_name(primary),
        mode=mode,
        sidecar=_profiler_name(sidecar) if sidecar is not None else None,
        program=_program_name(command) if command else None,
        arguments=len(command) - 1 if command else None,
        profiler_args=len(ctx.profiler_args),
        out_dir_name=out_dir.name,
    )
    _log.debug(
        "profile.options",
        "the options given",
        profiler_options=ctx.options,
        sidecar_options=sidecar_options,
    )
    _log.debug(
        "profile.folders",
        "the folders of this run",
        out_dir=out_dir,
        captures=ctx.raw_dir,
        cwd=ctx.cwd,
        env_replaced=ctx.env is not None,
    )
    base.log_launcher_rank()


def _program_name(command: Sequence[str]) -> str | None:
    """Returns the name of the program, or None if that could be an argument.

    The command of the tensorrt profiler can start with a flag, and a user can
    put a whole command in quotes.
    """
    first = command[0]
    if first.startswith("-") or re.search(r"[\s=]", first):
        return None
    return pathlib.PurePath(first).name


def _log_captures(raw_dir: pathlib.Path) -> None:
    """Logs how much the profiler wrote."""
    if not _log.is_enabled(logging.INFO):
        return
    try:
        bytes_by_name = {
            str(path.relative_to(raw_dir)): path.stat().st_size
            for path in sorted(raw_dir.rglob("*"))
            if path.is_file()
        }
    except OSError:
        return
    _log.info(
        "profile.captures",
        "what the profiler wrote",
        files=len(bytes_by_name),
        megabytes=round(sum(bytes_by_name.values()) / 1e6, 3),
    )
    _log.debug(
        "profile.capture_files",
        "the first files, with their size in bytes",
        file_bytes=dict(itertools.islice(bytes_by_name.items(), 10)),
    )


class ProfileSession:
    """Context manager for in-process and sidecar profiling captures.

    Use ``with cta.profile(...) as prof:`` to profile a Python block, optionally
    marking iterations with ``with prof.step(i):`` and nested regions with
    ``with prof.scope("forward"):``. After the block exits cleanly,
    ``prof.result`` holds the :class:`cta.profiling.base.ProfileResult`.
    """

    def __init__(
        self,
        profiler: str | plugins.Profiler,
        *,
        out_dir: str | pathlib.Path | None = None,
        label: str | None = None,
        sidecar: str | plugins.Profiler | None = None,
        keep_raw: bool = False,
        overwrite: bool = False,
        options: Mapping[str, Any] | None = None,
        sidecar_options: Mapping[str, Any] | None = None,
        profiler_args: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Configures a profiling session without starting it yet."""
        self._primary_spec = profiler
        self._sidecar_spec = sidecar
        self._out_dir_arg = out_dir
        self._label_arg = label
        self._keep_raw = keep_raw
        self._overwrite = overwrite
        self._options = dict(options or {})
        self._sidecar_options = dict(sidecar_options or {})
        self._profiler_args = tuple(str(arg) for arg in profiler_args)
        self._metadata = dict(metadata or {})

        self._primary: plugins.Profiler | None = None
        self._sidecar: plugins.Profiler | None = None
        self._primary_ctx: base.ProfilerContext | None = None
        self._sidecar_ctx: base.ProfilerContext | None = None
        self._primary_state: Any = None
        self._sidecar_state: Any = None
        self._stage_tmp: tempfile.TemporaryDirectory[str] | None = None
        self._out_dir: pathlib.Path | None = None
        self._existed_before = False
        self._label = ""
        self._start_ns = 0
        self._next_step = 0
        self._steps_marked = 0
        self._result: base.ProfileResult | None = None

    @property
    def recorder(self) -> recorder_mod.TraceRecorder:
        """Returns the session's :class:`TraceRecorder`."""
        if self._primary_ctx is None:
            raise RuntimeError(
                "ProfileSession.recorder is only available inside the "
                "'with cta.profile(...):' block."
            )
        return self._primary_ctx.recorder

    @property
    def result(self) -> base.ProfileResult | None:
        """Returns the completed :class:`ProfileResult`, or None."""
        return self._result

    def _prepare(
        self,
    ) -> tuple[
        plugins.Profiler,
        base.ProfilerContext,
        plugins.Profiler | None,
        base.ProfilerContext | None,
        tempfile.TemporaryDirectory[str],
    ]:
        """Checks the arguments and sets up the folders and contexts."""
        primary = resolve_profiler(self._primary_spec)
        primary_modes = _profiler_modes(primary)
        if "inprocess" not in primary_modes and "sidecar" not in primary_modes:
            raise ValueError(
                f"Profiler '{_profiler_name(primary)}' only supports modes "
                f"{primary_modes} and cannot be used as a Python context "
                "manager; use cta.profile_command() instead."
            )

        sidecar: plugins.Profiler | None = None
        if self._sidecar_spec is not None:
            sidecar = resolve_profiler(self._sidecar_spec)
            if "sidecar" not in _profiler_modes(sidecar):
                raise ValueError(
                    f"Profiler '{_profiler_name(sidecar)}' does not support "
                    "sidecar mode."
                )
            base.warn_about_unknown_options(sidecar, self._sidecar_options)
        base.warn_about_unknown_options(primary, self._options)

        primary_name = _profiler_name(primary)
        out_dir, existed_before = bundle_mod.resolve_out_dir(
            self._out_dir_arg,
            profiler=primary_name,
            label=self._label_arg,
            overwrite=self._overwrite,
        )
        label = self._label_arg or out_dir.name

        stage_tmp = tempfile.TemporaryDirectory(prefix="cta_profile_")
        stage_root = pathlib.Path(stage_tmp.name)
        primary_raw = stage_root / "raw"
        primary_raw.mkdir(parents=True, exist_ok=True)
        primary_tables = stage_root / "tables"
        primary_tables.mkdir(parents=True, exist_ok=True)

        primary_ctx = base.ProfilerContext(
            raw_dir=primary_raw,
            tables_dir=primary_tables,
            options=self._options,
            profiler_args=self._profiler_args,
            recorder=recorder_mod.TraceRecorder(),
            keep_raw=self._keep_raw,
            label=label,
        )
        sidecar_ctx: base.ProfilerContext | None = None
        if sidecar is not None:
            sc_raw = stage_root / "sidecar_raw"
            sc_raw.mkdir(parents=True, exist_ok=True)
            sc_tables = stage_root / "sidecar_tables"
            sc_tables.mkdir(parents=True, exist_ok=True)
            sidecar_ctx = base.ProfilerContext(
                raw_dir=sc_raw,
                tables_dir=sc_tables,
                options=self._sidecar_options,
                profiler_args=(),
                recorder=recorder_mod.TraceRecorder(),
                keep_raw=self._keep_raw,
                label=label,
            )

        self._primary = primary
        self._sidecar = sidecar
        self._primary_ctx = primary_ctx
        self._sidecar_ctx = sidecar_ctx
        self._stage_tmp = stage_tmp
        self._out_dir = out_dir
        self._existed_before = existed_before
        self._label = label
        self._next_step = 0
        self._steps_marked = 0
        self._result = None
        _log_setup(
            primary,
            primary_ctx,
            sidecar,
            self._sidecar_options,
            out_dir,
            mode="inprocess",
        )
        return primary, primary_ctx, sidecar, sidecar_ctx, stage_tmp

    def __enter__(self) -> ProfileSession:
        """Starts the primary profiler (and optional sidecar)."""
        with log.fields(**base.rank_fields()):
            primary, primary_ctx, sidecar, sidecar_ctx, stage_tmp = (
                self._prepare()
            )
        sidecar_started = False
        # cProfile records what is called after the start and before the stop,
        # so nothing else is called there.
        try:
            if sidecar is not None and sidecar_ctx is not None:
                self._sidecar_state = sidecar.start(sidecar_ctx)  # type: ignore[attr-defined]
                sidecar_started = True
            self._primary_state = primary.start(primary_ctx)  # type: ignore[attr-defined]
            self._start_ns = time.perf_counter_ns()
        except BaseException:
            if sidecar_started and sidecar is not None and sidecar_ctx:
                with log.fields(**base.rank_fields()):
                    _stop_after_error(sidecar, self._sidecar_state, sidecar_ctx)
            stage_tmp.cleanup()
            self._stage_tmp = None
            raise
        return self

    @contextlib.contextmanager
    def step(self, step_id: int | None = None) -> Iterator[int]:
        """Marks one step/iteration inside the profiling session.

        Delegates to ``profiler.on_step`` if the profiler provides it; always
        records wall-clock timing if the profiler does not manage steps itself.

        Args:
            step_id: Explicit step number, or None to auto-increment from 0.

        Yields:
            The resolved integer step id.
        """
        if self._primary is None or self._primary_ctx is None:
            raise RuntimeError(
                "ProfileSession.step() must be called inside the 'with' block."
            )
        resolved_id = self._next_step if step_id is None else int(step_id)
        self._next_step = max(self._next_step, resolved_id + 1)
        self._steps_marked += 1

        hook = getattr(self._primary, "on_step", None)
        if callable(hook):
            with hook(self._primary_state, resolved_id, self._primary_ctx):
                yield resolved_id
            return

        t0 = time.perf_counter_ns()
        try:
            yield resolved_id
        finally:
            t1 = time.perf_counter_ns()
            self._primary_ctx.recorder.add_step(resolved_id, t0, t1)

    @contextlib.contextmanager
    def scope(self, name: str) -> Iterator[None]:
        """Marks a named nested range inside the profiling session."""
        if self._primary is None or self._primary_ctx is None:
            raise RuntimeError(
                "ProfileSession.scope() must be called inside the 'with' block."
            )
        hook = getattr(self._primary, "on_scope", None)
        if callable(hook):
            with hook(self._primary_state, name, self._primary_ctx):
                yield
            return
        yield

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Stops profilers, then converts on success or discards on failure."""
        assert self._primary is not None
        duration_s = (time.perf_counter_ns() - self._start_ns) / 1e9
        stop_error: BaseException | None = None
        try:
            self._primary.stop(self._primary_state, self._primary_ctx)  # type: ignore[attr-defined]
        except BaseException as exc:
            stop_error = exc
        self._finish(exc_type, stop_error, duration_s)

    @base.logs_rank
    def _finish(
        self,
        exc_type: type[BaseException] | None,
        stop_error: BaseException | None,
        duration_s: float,
    ) -> None:
        """Does what is left after the primary profiler has stopped."""
        assert self._primary is not None
        assert self._primary_ctx is not None
        assert self._out_dir is not None
        sc_raw = self._sidecar_ctx.raw_dir if self._sidecar_ctx else None
        try:
            if self._sidecar is not None and self._sidecar_ctx is not None:
                try:
                    self._sidecar.stop(  # type: ignore[attr-defined]
                        self._sidecar_state, self._sidecar_ctx
                    )
                except BaseException as exc:
                    if stop_error is None:
                        stop_error = exc
                    else:
                        _log_dropped_error(self._sidecar, exc)

            if exc_type is None and stop_error is not None:
                raise stop_error
            if exc_type is not None:
                if stop_error is not None:
                    _log_dropped_error(self._primary, stop_error)
                bundle_mod.cleanup_failed_run(
                    self._out_dir,
                    existed_before=self._existed_before,
                    raw_dir=self._primary_ctx.raw_dir,
                    keep_raw=self._keep_raw,
                    sidecar_raw_dir=sc_raw,
                )
                return

            _log.info(
                "profile.steps",
                "the steps that were marked",
                steps=self._steps_marked,
                timed_by=(
                    _profiler_name(self._primary)
                    if callable(getattr(self._primary, "on_step", None))
                    else "cta"
                ),
            )
            _log_captures(self._primary_ctx.raw_dir)
            merged = _convert(
                self._primary,
                self._primary_ctx,
                self._sidecar,
                self._sidecar_ctx,
                self._sidecar_state,
                self._primary_state,
            )
            primary_name = _profiler_name(self._primary)
            sidecar_name = (
                _profiler_name(self._sidecar)
                if self._sidecar is not None
                else None
            )
            written, raw_paths, bundle_meta = bundle_mod.write_canonical_bundle(
                self._out_dir,
                merged,
                label=self._label,
                profiler=primary_name,
                sidecar=sidecar_name,
                command=None,
                duration_s=duration_s,
                options=self._options,
                profiler_args=self._profiler_args,
                metadata=self._metadata,
                raw_dir=self._primary_ctx.raw_dir,
                keep_raw=self._keep_raw,
                sidecar_raw_dir=sc_raw,
                world_size=base.launcher_rank()[1],
            )
            resolved_bundle = discovery.resolve_bundle(self._out_dir)
            self._result = base.ProfileResult(
                bundle_dir=self._out_dir,
                bundle=resolved_bundle,
                tables=written,
                raw_paths=raw_paths,
                profiler=primary_name,
                sidecar=sidecar_name,
                duration_s=duration_s,
                exit_code=0,
                metadata=bundle_meta,
            )
            return
        except BaseException:
            if exc_type is None:
                bundle_mod.cleanup_failed_run(
                    self._out_dir,
                    existed_before=self._existed_before,
                    raw_dir=self._primary_ctx.raw_dir,
                    keep_raw=self._keep_raw,
                    sidecar_raw_dir=sc_raw,
                )
            raise
        finally:
            if self._stage_tmp is not None:
                self._stage_tmp.cleanup()
                self._stage_tmp = None


def profile(
    profiler: str | plugins.Profiler,
    *,
    out_dir: str | pathlib.Path | None = None,
    label: str | None = None,
    sidecar: str | plugins.Profiler | None = None,
    keep_raw: bool = False,
    overwrite: bool = False,
    options: Mapping[str, Any] | None = None,
    sidecar_options: Mapping[str, Any] | None = None,
    profiler_args: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> ProfileSession:
    """Returns a context manager that profiles a Python block into a CTA bundle.

    Args:
        profiler: Registered profiler name (e.g. ``"cprofile"``, ``"kineto"``,
            ``"jax"``, ``"chakra"``, ``"jtop"``) or a custom profiler instance.
        out_dir: Destination RunBundle directory; defaults to
            ``./cta_profiles/<label_or_profiler>_<YYYYMMDD_HHMMSS>/``.
        label: Run label stored in ``bundle.yaml``.
        sidecar: Optional sidecar profiler name or instance (e.g. ``"jtop"``).
        keep_raw: If True, keep raw profiler files under ``<out_dir>/raw/``.
        overwrite: If True, allow overwriting an existing non-empty directory.
        options: Profiler-specific structured options.
        sidecar_options: Options passed to the sidecar profiler.
        profiler_args: Extra raw arguments passed through to the profiler.
        metadata: Extra key/value metadata written into ``bundle.yaml``.

    Returns:
        A :class:`ProfileSession` context manager whose ``.result`` attribute
        holds the :class:`cta.profiling.base.ProfileResult` after a clean exit.
    """
    return ProfileSession(
        profiler,
        out_dir=out_dir,
        label=label,
        sidecar=sidecar,
        keep_raw=keep_raw,
        overwrite=overwrite,
        options=options,
        sidecar_options=sidecar_options,
        profiler_args=profiler_args,
        metadata=metadata,
    )


@base.logs_rank
def profile_command(
    profiler: str | plugins.Profiler,
    command: Sequence[str],
    *,
    out_dir: str | pathlib.Path | None = None,
    label: str | None = None,
    sidecar: str | plugins.Profiler | None = None,
    keep_raw: bool = False,
    overwrite: bool = False,
    options: Mapping[str, Any] | None = None,
    sidecar_options: Mapping[str, Any] | None = None,
    profiler_args: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | pathlib.Path | None = None,
) -> base.ProfileResult:
    """Runs an external command under a CTA wrapper profiler.

    Supports subprocess profilers (``nsys``, ``ncu``, ``tensorrt``, ``perf``,
    ``cprofile``, ``kineto``, ``jax``, ``chakra``), standalone sidecar
    profilers (``jtop``), and custom hooks registered via
    :func:`cta.register_profiler`.

    On non-zero exit code or ``KeyboardInterrupt``, skips conversion, cleans
    up the output directory (preserving ``raw/`` only if ``keep_raw=True``),
    and raises :class:`cta.profiling.base.ProfileCommandError` (or re-raises
    ``KeyboardInterrupt``).

    Args:
        profiler: Registered profiler name or profiler instance.
        command: Target command argv to profile (must be non-empty).
        out_dir: Destination RunBundle directory, or None for timestamped
            default under ``./cta_profiles/``.
        label: Display label stored in ``bundle.yaml``.
        sidecar: Optional sidecar profiler to co-record alongside primary.
        keep_raw: If True, keep raw profiler files under ``<out_dir>/raw/``.
        overwrite: If True, allow overwriting an existing non-empty directory.
        options: Structured profiler options (``--opt key=value``).
        sidecar_options: Options passed to the sidecar profiler.
        profiler_args: Extra raw CLI flags passed through to the profiler.
        metadata: Extra key/value metadata written into ``bundle.yaml``.
        env: Optional environment mapping for the child process.
        cwd: Optional working directory for the child process.

    Returns:
        The :class:`cta.profiling.base.ProfileResult` of the captured bundle.

    Raises:
        ValueError: ``command`` is empty or the profiler mode is unsupported.
        FileExistsError: Explicit ``out_dir`` is non-empty without overwrite.
        ProfileCommandError: The wrapped command exited non-zero.
    """
    cmd_tuple = tuple(str(part) for part in command)
    if not cmd_tuple:
        raise ValueError("profile_command requires a non-empty command.")

    primary = resolve_profiler(profiler)
    primary_name = _profiler_name(primary)
    primary_modes = _profiler_modes(primary)
    is_subprocess = "subprocess" in primary_modes
    is_sidecar_only = not is_subprocess and "sidecar" in primary_modes
    if not is_subprocess and not is_sidecar_only:
        raise ValueError(
            f"Profiler '{primary_name}' only supports modes {primary_modes} "
            "and cannot wrap a subprocess command; use 'with cta.profile(...)'."
        )

    sidecar_obj: plugins.Profiler | None = None
    if sidecar is not None:
        sidecar_obj = resolve_profiler(sidecar)
        if "sidecar" not in _profiler_modes(sidecar_obj):
            raise ValueError(
                f"Profiler '{_profiler_name(sidecar_obj)}' does not support "
                "sidecar mode."
            )

    opts = dict(options or {})
    sc_opts = dict(sidecar_options or {})
    base.warn_about_unknown_options(primary, opts)
    if sidecar_obj is not None:
        base.warn_about_unknown_options(sidecar_obj, sc_opts)
    resolved_out_dir, existed_before = bundle_mod.resolve_out_dir(
        out_dir,
        profiler=primary_name,
        label=label,
        overwrite=overwrite,
    )
    run_label = label or resolved_out_dir.name
    extra_args = tuple(str(arg) for arg in profiler_args)

    with tempfile.TemporaryDirectory(prefix="cta_profile_") as stage_name:
        stage_root = pathlib.Path(stage_name)
        raw_dir = stage_root / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        tables_dir = stage_root / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)

        primary_ctx = base.ProfilerContext(
            raw_dir=raw_dir,
            tables_dir=tables_dir,
            options=opts,
            profiler_args=extra_args,
            recorder=recorder_mod.TraceRecorder(),
            keep_raw=keep_raw,
            label=run_label,
            env=env,
            cwd=cwd,
        )
        sidecar_ctx: base.ProfilerContext | None = None
        sc_raw = stage_root / "sidecar_raw"
        if sidecar_obj is not None:
            sc_raw.mkdir(parents=True, exist_ok=True)
            sc_tables = stage_root / "sidecar_tables"
            sc_tables.mkdir(parents=True, exist_ok=True)
            sidecar_ctx = base.ProfilerContext(
                raw_dir=sc_raw,
                tables_dir=sc_tables,
                options=sc_opts,
                profiler_args=(),
                recorder=recorder_mod.TraceRecorder(),
                keep_raw=keep_raw,
                label=run_label,
            )

        _log_setup(
            primary,
            primary_ctx,
            sidecar_obj,
            sc_opts,
            resolved_out_dir,
            mode="subprocess" if is_subprocess else "sidecar",
            command=cmd_tuple,
        )
        primary_state: Any = None
        sidecar_state: Any = None
        primary_started = False
        sidecar_started = False

        try:
            if is_subprocess:
                prepare = getattr(primary, "prepare", None)
                if callable(prepare):
                    prepare(primary_ctx)
                wrapped_cmd = primary.build_command(cmd_tuple, primary_ctx)  # type: ignore[attr-defined]
            else:
                wrapped_cmd = list(cmd_tuple)

            if sidecar_obj is not None and sidecar_ctx is not None:
                sidecar_state = sidecar_obj.start(sidecar_ctx)  # type: ignore[attr-defined]
                sidecar_started = True
            if is_sidecar_only:
                primary_state = primary.start(primary_ctx)  # type: ignore[attr-defined]
                primary_started = True

            with _log.span("profile.command", "running the program") as span:
                t0 = time.perf_counter_ns()
                completed = subprocess.run(
                    wrapped_cmd,
                    check=False,
                    env=dict(env) if env is not None else None,
                    cwd=str(cwd) if cwd is not None else None,
                )
                duration_s = (time.perf_counter_ns() - t0) / 1e9
                span.set(exit_code=completed.returncode)
        except BaseException:
            if primary_started:
                _stop_after_error(primary, primary_state, primary_ctx)
            if sidecar_started and sidecar_obj is not None and sidecar_ctx:
                _stop_after_error(sidecar_obj, sidecar_state, sidecar_ctx)
            bundle_mod.cleanup_failed_run(
                resolved_out_dir,
                existed_before=existed_before,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
            )
            raise

        stop_error: BaseException | None = None
        if primary_started:
            try:
                primary.stop(primary_state, primary_ctx)  # type: ignore[attr-defined]
            except BaseException as exc:
                stop_error = exc
        if sidecar_started and sidecar_obj is not None and sidecar_ctx:
            try:
                sidecar_obj.stop(sidecar_state, sidecar_ctx)  # type: ignore[attr-defined]
            except BaseException as exc:
                if stop_error is None:
                    stop_error = exc
                else:
                    _log_dropped_error(sidecar_obj, exc)

        _log_captures(raw_dir)
        if completed.returncode != 0:
            bundle_mod.cleanup_failed_run(
                resolved_out_dir,
                existed_before=existed_before,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
            )
            raise base.ProfileCommandError(
                completed.returncode, cmd_tuple, primary_name
            )
        if stop_error is not None:
            bundle_mod.cleanup_failed_run(
                resolved_out_dir,
                existed_before=existed_before,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
            )
            raise stop_error

        try:
            merged = _convert(
                primary,
                primary_ctx,
                sidecar_obj,
                sidecar_ctx,
                sidecar_state,
                *(() if is_subprocess else (primary_state,)),
            )
            sidecar_name = (
                _profiler_name(sidecar_obj) if sidecar_obj is not None else None
            )
            written, raw_paths, bundle_meta = bundle_mod.write_canonical_bundle(
                resolved_out_dir,
                merged,
                label=run_label,
                profiler=primary_name,
                sidecar=sidecar_name,
                command=cmd_tuple,
                duration_s=duration_s,
                options=opts,
                profiler_args=extra_args,
                metadata=metadata,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
                world_size=base.launcher_rank()[1],
            )
            resolved_bundle = discovery.resolve_bundle(resolved_out_dir)
            return base.ProfileResult(
                bundle_dir=resolved_out_dir,
                bundle=resolved_bundle,
                tables=written,
                raw_paths=raw_paths,
                profiler=primary_name,
                sidecar=sidecar_name,
                duration_s=duration_s,
                exit_code=0,
                metadata=bundle_meta,
            )
        except BaseException:
            bundle_mod.cleanup_failed_run(
                resolved_out_dir,
                existed_before=existed_before,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
            )
            raise
