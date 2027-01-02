"""Public protocols, context and result types for CTA wrapper profilers.

Third-party profilers plug into CTA by implementing one or more of the
lifecycle protocols below (:class:`SubprocessProfiler`,
:class:`InProcessProfiler`, :class:`SidecarProfiler`) and registering the
class with :func:`cta.register_profiler` (or passing an instance directly to
:func:`cta.profile` / :func:`cta.profile_command`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import functools
import os
import pathlib
import shutil
from typing import Any, Protocol, runtime_checkable, TYPE_CHECKING

import polars as pl

from cta import log
from cta import models
from cta import plugins
from cta.ingest import cache

if TYPE_CHECKING:
    from cta.profiling import recorder as recorder_mod

_log = log.get_logger(__name__)

TableOutput = pl.DataFrame | pathlib.Path

# (rank, world size) variables of torchrun, Open MPI, MPICH and Slurm.
_LAUNCHER_ENV = (
    ("RANK", "WORLD_SIZE"),
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
    ("PMI_RANK", "PMI_SIZE"),
    ("SLURM_PROCID", "SLURM_NTASKS"),
)


def launcher_rank() -> tuple[int, int]:
    """Returns this process's ``(rank, world_size)``; ``(0, 1)`` on its own."""
    rank, size, _ = _find_launcher()
    return rank, size


def _find_launcher() -> tuple[int, int, str | None]:
    """Returns the rank, the world size and the variable that has the rank."""
    for rank_key, size_key in _LAUNCHER_ENV:
        try:
            rank, size = int(os.environ[rank_key]), int(os.environ[size_key])
        except (KeyError, ValueError):
            continue
        if 0 <= rank < size:
            return rank, size, rank_key
    return 0, 1, None


def log_launcher_rank() -> None:
    """Logs which launcher variable the rank of this process comes from."""
    rank, size, variable = _find_launcher()
    unused = [
        f"{rank_key}, {size_key}"
        for rank_key, size_key in _LAUNCHER_ENV
        if rank_key in os.environ and variable is None
    ]
    if variable is not None:
        _log.info(
            "profile.rank", "rank %d of %d, from %s", rank, size, variable
        )
    elif unused:
        _log.warning(
            "profile.rank_unknown",
            "the launcher's variables are not a rank and a world size, so "
            "this is rank 0 of 1",
            variables=unused,
        )


def rank_fields() -> dict[str, int]:
    """Returns the log field that tells the processes of a launcher apart."""
    rank, size = launcher_rank()
    return {"rank": rank} if size > 1 else {}


def logs_rank[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Adds :func:`rank_fields` to what a function logs."""

    @functools.wraps(function)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        with log.fields(**rank_fields()):
            return function(*args, **kwargs)

    return run


def find_tool(
    profiler: str, tool: str, options: Mapping[str, Any], *variables: str
) -> str:
    """Finds the program that a profiler wraps.

    Args:
        profiler: Name of the profiler, for the error.
        tool: Name of the program.
        options: The profiler's options. ``executable`` comes first.
        variables: Environment variables that can hold the path. They are
            used if the program is not on PATH.

    Returns:
        The path of the program.

    Raises:
        RuntimeError: The program is not found.
    """
    places = [
        ("the executable option", options.get("executable")),
        ("PATH", shutil.which(tool)),
        *((variable, os.environ.get(variable)) for variable in variables),
    ]
    for place, path in places:
        if path:
            _log.debug(
                "profile.tool", "%s found through %s", tool, place, path=path
            )
            return str(path)
    raise RuntimeError(
        f"Cannot run '{profiler}' profiler: '{tool}' executable not found on "
        f"PATH (set {variables[0]} or pass --opt executable=/path/to/{tool})."
    )


def warn_about_unknown_options(
    profiler: plugins.Profiler, options: Mapping[str, Any]
) -> None:
    """Warns about options that a profiler does not have, such as a typo.

    Args:
        profiler: The profiler. One whose class does not list its
            ``option_names`` is not checked. A subclass can read more options
            than its parent, so it needs a list of its own.
        options: The options it was given.
    """
    known = vars(type(profiler)).get("option_names")
    unknown = [] if known is None else sorted(set(options) - set(known))
    if unknown:
        log.warn(
            "profile.unknown_option",
            "%s has no option %s, so it is ignored (%s)",
            getattr(profiler, "name", type(profiler).__name__),
            " or ".join(f"'{name}'" for name in unknown),
            f"its options: {', '.join(known)}" if known else "it has none",
            stacklevel=4,
        )


def tag_rank(tables: Mapping[str, TableOutput]) -> dict[str, TableOutput]:
    """Moves the ranks of one profiler's tables to the launcher's place.

    A capture sees only its own processes, which the adapters number from 0.
    Without this, the bundles of several launcher ranks would collapse into
    one. A capture of several ranks, such as ``torchrun`` on one node of a
    Slurm job, is taken to be as large as those of the launcher ranks before
    it. Tables that hold no rank 0 carry their real ranks already.

    Args:
        tables: The tables of one profiler, which share one numbering.

    Returns:
        The tables by name, read into memory unless this is launcher rank 0.
    """
    launcher, _ = launcher_rank()
    if launcher == 0:
        return dict(tables)
    frames = {
        name: value
        if isinstance(value, pl.DataFrame)
        else pl.read_parquet(value, glob=False)
        for name, value in tables.items()
    }
    ranks = {
        rank
        for frame in frames.values()
        if "rank" in frame.columns
        for rank in frame["rank"].drop_nulls().unique()
    }
    first_rank = launcher * (max(ranks) + 1) if 0 in ranks else 0
    if ranks:
        _log.debug(
            "profile.ranks_moved",
            "the ranks of the capture are moved up by %d",
            first_rank,
            tables=sorted(frames),
        )
    return {
        name: frame.with_columns(
            (pl.col("rank") + first_rank).cast(frame.schema["rank"])
        )
        if "rank" in frame.columns
        else frame
        for name, frame in frames.items()
    }


class ProfileCommandError(RuntimeError):
    """Raised when a wrapped subprocess command exits with a non-zero code.

    Attributes:
        exit_code: Process exit code returned by the wrapped command.
        command: The wrapped command sequence that failed.
    """

    def __init__(
        self, exit_code: int, command: Sequence[str], profiler: str = ""
    ) -> None:
        """Initialises the error with the failing command and exit code."""
        self.exit_code = int(exit_code)
        self.command = tuple(str(part) for part in command)
        joined = " ".join(self.command)
        under = f" under '{profiler}'" if profiler else ""
        super().__init__(
            f"Profiled command exited with code {self.exit_code}{under}: "
            f"{joined}"
        )


@dataclasses.dataclass(slots=True)
class ProfilerContext:
    """Runtime context passed to profiler lifecycle hooks.

    Attributes:
        raw_dir: Staging directory where raw profiler files are captured.
        tables_dir: Staging directory where converted Parquet tables may be
            written (for example when delegating to an existing CTA adapter).
        options: Parsed profiler options (from ``--opt key=value`` or
            ``options=``).
        profiler_args: Extra raw CLI arguments passed through via ``--arg``
            or ``profiler_args=``.
        recorder: High-level :class:`cta.profiling.recorder.TraceRecorder` for
            emitting CTA tables without hand-crafting Polars schemas.
        keep_raw: Whether raw captured files will be preserved in ``raw/``.
        label: Display label of the resulting run bundle.
        env: Environment for the profiled subprocess, or None to inherit.
        cwd: Working directory for the profiled subprocess, or None to inherit.
    """

    raw_dir: pathlib.Path
    tables_dir: pathlib.Path
    options: Mapping[str, Any]
    profiler_args: tuple[str, ...]
    recorder: recorder_mod.TraceRecorder
    keep_raw: bool = False
    label: str = ""
    env: Mapping[str, str] | None = None
    cwd: str | pathlib.Path | None = None


@dataclasses.dataclass(slots=True)
class ProfileResult:
    """Result of a completed profiling capture and conversion.

    Attributes:
        bundle_dir: Directory holding the canonical CTA RunBundle.
        bundle: Resolved :class:`cta.models.RunBundle` ready for analysis.
        tables: Mapping of canonical table name to its Parquet path in
            ``<bundle_dir>/tables/``.
        raw_paths: Raw profiler files kept under ``<bundle_dir>/raw/``
            (empty unless ``keep_raw=True``).
        profiler: Primary profiler name.
        sidecar: Optional sidecar profiler name, or None.
        duration_s: Wall-clock duration of the captured run in seconds.
        exit_code: Exit code of the wrapped command (0 for Python sessions).
        metadata: Metadata written to ``bundle.yaml``.
    """

    bundle_dir: pathlib.Path
    bundle: models.RunBundle
    tables: dict[str, pathlib.Path]
    raw_paths: tuple[pathlib.Path, ...] = ()
    profiler: str = ""
    sidecar: str | None = None
    duration_s: float = 0.0
    exit_code: int = 0
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def analyze(self, **kwargs: Any) -> models.Report:
        """Runs :func:`cta.analyze` on this captured bundle."""
        from cta import api

        return api.analyze(self.bundle, **kwargs)

    def inspect(self, **kwargs: Any) -> dict[str, Any]:
        """Runs :func:`cta.inspect_trace` on this captured bundle."""
        from cta import api

        return api.inspect_trace(self.bundle, **kwargs)


@runtime_checkable
class SubprocessProfiler(plugins.Profiler, Protocol):
    """Hook protocol for profilers that wrap an external command."""

    def build_command(
        self, command: Sequence[str], ctx: ProfilerContext
    ) -> list[str]:
        """Returns the profiler-wrapped argv for ``command``."""

    def convert(self, ctx: ProfilerContext) -> dict[str, TableOutput]:
        """Converts raw captured artifacts into canonical CTA tables."""


@runtime_checkable
class InProcessProfiler(plugins.Profiler, Protocol):
    """Hook protocol for in-process Python profilers."""

    def start(self, ctx: ProfilerContext) -> Any:
        """Starts profiling and returns an opaque state handle."""

    def stop(self, state: Any, ctx: ProfilerContext) -> None:
        """Stops profiling for the given state handle."""

    def convert(
        self, ctx: ProfilerContext, state: Any = None
    ) -> dict[str, TableOutput]:
        """Converts captured state/artifacts into canonical CTA tables."""


@runtime_checkable
class SidecarProfiler(plugins.Profiler, Protocol):
    """Hook protocol for background telemetry sidecar profilers."""

    def start(self, ctx: ProfilerContext) -> Any:
        """Starts background sampling and returns an opaque state handle."""

    def stop(self, state: Any, ctx: ProfilerContext) -> None:
        """Stops background sampling cleanly."""

    def convert(
        self, ctx: ProfilerContext, state: Any = None
    ) -> dict[str, TableOutput]:
        """Converts captured telemetry into canonical CTA tables."""


def parse_option_value(raw: str) -> Any:
    """Coerces a CLI ``--opt`` string value to bool, int, float or str."""
    lower = raw.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_options(items: Sequence[str] | None) -> dict[str, Any]:
    """Parses ``KEY=VALUE`` option strings into a dictionary.

    Args:
        items: Sequence of ``"key=value"`` strings, or None.

    Returns:
        Dictionary of parsed option keys and coerced values.

    Raises:
        ValueError: An item does not contain ``"="`` or has an empty key.
    """
    parsed: dict[str, Any] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(
                f"Invalid option {item!r}: expected 'key=value' format."
            )
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(
                f"Invalid option {item!r}: option key must not be empty."
            )
        parsed[key] = parse_option_value(raw_value.strip())
    return parsed


def ingest_with_adapter(
    adapter_name: str,
    paths: Sequence[pathlib.Path],
    out_dir: pathlib.Path,
    *,
    world_size: int | None = None,
) -> dict[str, pathlib.Path]:
    """Converts raw trace files using an existing registered CTA adapter.

    Args:
        adapter_name: Registered name in ``cta.plugins.ADAPTERS``.
        paths: Raw trace file paths to ingest.
        out_dir: Directory where the adapter writes Parquet tables.
        world_size: Explicit world size; defaults to the larger of
            ``len(paths)`` and the launcher's world size.

    Returns:
        Mapping of table name -> written Parquet file path.

    Raises:
        FileNotFoundError: ``paths`` is empty or a file does not exist.
    """
    resolved = tuple(pathlib.Path(p).resolve() for p in paths)
    if not resolved:
        raise FileNotFoundError(
            f"No raw trace files captured for adapter '{adapter_name}'."
        )
    for path in resolved:
        if not path.is_file():
            raise FileNotFoundError(f"Captured trace file not found: {path}")
    adapter = plugins.ADAPTERS[adapter_name]
    artifact = models.TraceArtifact(
        format=adapter_name,
        paths=resolved,
        world_size=(
            world_size
            if world_size is not None
            else max(len(resolved), launcher_rank()[1])
        ),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (
        log.fields(format=adapter_name),
        _log.debug_span(
            "profile.ingest",
            "reading the capture",
            files=len(resolved),
            world_size=artifact.world_size,
        ),
        cache.notes_of(adapter),
    ):
        return adapter.ingest(artifact, out_dir)


def noop_context() -> contextlib.AbstractContextManager[None]:
    """Returns a no-op context manager for optional lifecycle hooks."""
    return contextlib.nullcontext()
