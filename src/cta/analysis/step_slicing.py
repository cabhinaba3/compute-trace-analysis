"""Step windows: which steps to keep, and which step each event falls in.

Shared by the adapters, the device aspects and the plot data layer, so every
view of a trace slices warm-up and step limits the same way.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import logging
import pathlib

import numpy as np
import polars as pl

from cta import log
from cta import models
from cta import table_schemas
from cta.analysis import intervals
from cta.ingest import cache

_log = log.get_logger(__name__)

# Formats whose adapters write a ``<format>.steps`` table, in the order
# ``first_format`` tries them.
TIMELINE_FORMATS = ("nsys", "kineto", "jax", "trtexec_timing", "cta")

# The tables that the rank, device and step options apply to.
_STEP_LIMITED_TABLES = ("steps", "kernels", "network_ops")
_LIMITED_TABLES = (*_STEP_LIMITED_TABLES, "cpu_functions")


def _step_windows(steps: pl.DataFrame) -> pl.DataFrame:
    """Returns per-rank step windows: ``_w0`` first start, ``_w1`` last end."""
    return steps.group_by("rank").agg(
        pl.col("start_ns").min().alias("_w0"),
        pl.col("end_ns").max().alias("_w1"),
    )


def _starts_a_step() -> pl.Expr:
    """Returns whether each row, in start order, starts a new step.

    Rows of one rank and step number that overlap in time are one step that
    several threads ran at once. The step table does not name the thread, so
    their kernels cannot be told apart.
    """
    latest_end_ns = pl.col("end_ns").cum_max().shift(1).over("rank", "step")
    return (pl.col("start_ns") >= latest_end_ns).fill_null(True)


def with_step_column(
    events: pl.DataFrame, steps: pl.DataFrame, column: str
) -> pl.DataFrame:
    """Adds a column of the step that each event belongs to.

    A rank can repeat a step number, for example when it runs one loop per
    GPU. An event belongs to the latest step with its rank and number that
    had started when the event was launched, or when it started if the launch
    is unknown. An event earlier than every such step gets the first. A step
    with several overlapping rows takes the column from its first row.

    Args:
        events: Kernels or calls with ``rank``, ``step`` and ``start_ns``,
            and optionally ``launch_ns``.
        steps: Step table with ``rank``, ``step``, ``start_ns``, ``end_ns``
            and ``column``.
        column: The column to add.

    Returns:
        The events in their order, with ``column``; null where no step has
        the event's rank and number.
    """
    keys = ["rank", "step"]
    time_ns = pl.col("start_ns")
    if "launch_ns" in events.columns:
        time_ns = pl.when(pl.col("launch_ns") >= 0).then("launch_ns")
        time_ns = time_ns.otherwise("start_ns")
    # A null time sorts first, so the first step also takes earlier events.
    is_repeat = pl.col("start_ns").cum_count().over(keys) > 1
    step_rows = (
        steps.sort("start_ns")
        .filter(_starts_a_step())
        .select(
            *keys, pl.when(is_repeat).then("start_ns").alias("_time_ns"), column
        )
    )
    event_rows = events.select(*keys, time_ns.alias("_time_ns"))
    matched = (
        pl.concat(
            [step_rows, event_rows.with_row_index("_event")],
            how="diagonal_relaxed",
        )
        .sort("_time_ns", "_event")
        .with_columns(pl.col(column).forward_fill().over(keys))
        .filter(pl.col("_event").is_not_null())
        .sort("_event")
    )
    return events.with_columns(matched[column])


def _kernels_in_steps(
    kernels: pl.DataFrame, steps: pl.DataFrame
) -> pl.DataFrame:
    """Keeps kernels of kept steps, and untagged ones in the kept window.

    A kernel of a dropped step stays out even when it runs inside the window,
    because GPU work can lag behind the step that launched it.

    Args:
        kernels: The kernels or calls to filter.
        steps: Every step, with a boolean ``_kept`` column.

    Returns:
        The kept kernels.
    """
    in_window = (pl.col("start_ns") >= pl.col("_w0")) & (
        pl.col("end_ns") <= pl.col("_w1")
    )
    return (
        with_step_column(kernels, steps, "_kept")
        .join(_step_windows(steps.filter("_kept")), on="rank", how="left")
        .filter(pl.col("_kept").fill_null(in_window))
        .drop("_kept", "_w0", "_w1")
    )


def _number_steps(steps: pl.DataFrame) -> pl.DataFrame:
    """Sorts steps by start and adds their position in the rank, from 1."""
    return (
        steps.sort("rank", "start_ns")
        .with_columns(_starts_a_step().alias("_is_new"))
        .with_columns(
            pl.when("_is_new")
            .then(pl.col("_is_new").cum_sum().over("rank"))
            .alias("_i")
        )
        .with_columns(pl.col("_i").forward_fill().over("rank", "step"))
        .drop("_is_new")
    )


def steps_on_longest_rank(
    steps: pl.DataFrame, config: models.AnalysisConfig
) -> int:
    """Returns the most steps that a requested rank has.

    Args:
        steps: The whole step table.
        config: Rank options.

    Returns:
        The number of steps; 0 when the requested ranks have none.
    """
    if config.ranks is not None:
        steps = steps.filter(pl.col("rank").is_in(list(config.ranks)))
    if steps.is_empty():
        return 0
    return int(_number_steps(steps)["_i"].to_numpy().max())


def skipped_warmup_steps(
    steps: pl.DataFrame, config: models.AnalysisConfig
) -> int:
    """Returns how many leading steps of each rank slicing leaves out.

    Args:
        steps: The whole step table.
        config: Rank and step options.

    Returns:
        ``config.warmup_steps``; 0 when no rank has more steps than that,
        because then nothing is skipped.
    """
    if config.warmup_steps <= 0:
        return 0
    if steps_on_longest_rank(steps, config) <= config.warmup_steps:
        return 0
    return config.warmup_steps


def _slice_steps_and_kernels_impl(
    steps: pl.DataFrame,
    kernels: pl.DataFrame,
    config: models.AnalysisConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if config.ranks is not None:
        steps = steps.filter(pl.col("rank").is_in(list(config.ranks)))
        if kernels.height:
            kernels = kernels.filter(pl.col("rank").is_in(list(config.ranks)))
    if (
        config.devices is not None
        and kernels.height
        and "device" in kernels.columns
    ):
        kernels = kernels.filter(pl.col("device").is_in(list(config.devices)))
    if steps.is_empty():
        return steps, kernels
    steps = _number_steps(steps)
    warmup_steps = max(config.warmup_steps, 0)
    if int(steps["_i"].to_numpy().max()) <= warmup_steps:
        # The engine warns about this, once per step table.
        warmup_steps = 0
    is_kept = pl.col("_i") > warmup_steps
    if config.max_steps is not None:
        is_kept &= pl.col("_i") <= warmup_steps + config.max_steps
    steps = steps.with_columns(is_kept.alias("_kept")).drop("_i")
    kept_steps = steps.filter("_kept").drop("_kept")

    if kernels.is_empty() or kept_steps.height == steps.height:
        return kept_steps, kernels
    return kept_steps, _kernels_in_steps(kernels, steps)


def slice_steps_and_kernels(
    steps: pl.DataFrame,
    kernels: pl.DataFrame,
    config: models.AnalysisConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Restricts steps and kernels to the requested ranks, devices and steps.

    Each row of the step table counts as one step, also when a rank repeats a
    step number, unless rows of the same number overlap in time: those are
    kept or dropped together (see :func:`with_step_column`).
    """
    session = cache.active_session()
    if session is None:
        return _slice_steps_and_kernels_impl(steps, kernels, config)
    return session.get_or_compute_slice(
        (steps, kernels),
        (
            config.ranks,
            config.devices,
            config.warmup_steps,
            config.max_steps,
        ),
        lambda: _slice_steps_and_kernels_impl(steps, kernels, config),
    )


def slice_network_ops(
    steps: pl.DataFrame | None,
    ops: pl.DataFrame,
    config: models.AnalysisConfig,
) -> pl.DataFrame:
    """Restricts network calls to the requested ranks, devices and steps.

    Like :func:`slice_steps_and_kernels`, except that the device filter
    keeps host calls (device -1), such as MPI and UCX, of the kept ranks.

    Args:
        steps: The trial's step table, or None to skip step slicing.
        ops: A ``network_ops`` table.
        config: Rank, device and step options.

    Returns:
        The kept calls.
    """
    if steps is not None:
        _, ops = slice_steps_and_kernels(
            steps, ops, dataclasses.replace(config, devices=None)
        )
    if config.ranks is not None:
        ops = ops.filter(pl.col("rank").is_in(list(config.ranks)))
    if config.devices is not None:
        ops = ops.filter(
            pl.col("device").is_in(list(config.devices))
            | (pl.col("device") == -1)
        )
    return ops


def gpu_metrics_in_steps(
    gpu_metrics: pl.DataFrame, steps: pl.DataFrame
) -> pl.DataFrame:
    """Keeps only the GPU-metric samples inside each rank's step window.

    The sampler runs for the whole capture, so medians over every sample
    mostly measure idle time before and after the profiled steps.

    Args:
        gpu_metrics: GPU-metric samples with ``rank`` and ``timestamp_ns``
            columns.
        steps: Step table with ``rank``, ``start_ns`` and ``end_ns``.

    Returns:
        The samples inside the step windows. Returns all samples when there
        are no steps, the samples have no ``rank`` column or nothing falls
        inside the windows (e.g. sources whose sample timestamps are not on
        the kernel clock).
    """
    if (
        gpu_metrics.is_empty()
        or steps.is_empty()
        or "rank" not in gpu_metrics.columns
    ):
        return gpu_metrics
    inside = (
        gpu_metrics.join(_step_windows(steps), on="rank", how="inner")
        .filter(pl.col("timestamp_ns").is_between(pl.col("_w0"), pl.col("_w1")))
        .drop("_w0", "_w1")
    )
    return inside if inside.height else gpu_metrics


def _read_if_present(
    table_paths: Mapping[str, pathlib.Path], key: str
) -> pl.DataFrame:
    """Reads the ``key`` table, or returns an empty frame when it is absent."""
    if key in table_paths:
        return cache.read_table(table_paths[key])
    return pl.DataFrame()


def first_format(
    table_paths: Mapping[str, pathlib.Path], table: str
) -> str | None:
    """Returns the format whose table is used when several have it.

    Args:
        table_paths: Mapping of table key to Parquet path for one trial.
        table: Bare name of a timeline table, such as ``kernels``.

    Returns:
        The first of ``TIMELINE_FORMATS`` with the table, or None.
    """
    for trace_format in TIMELINE_FORMATS:
        if f"{trace_format}.{table}" in table_paths:
            return trace_format
    return None


def pick_timeline_tables(
    table_paths: dict[str, pathlib.Path],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Reads the step, kernel and runtime tables of one trial."""
    trace_format = first_format(table_paths, "steps")
    if trace_format is None:
        raise KeyError("No timeline steps table found in bundle")
    steps = cache.read_table(table_paths[f"{trace_format}.steps"])
    kernels = _read_if_present(table_paths, f"{trace_format}.kernels")
    runtime = _read_if_present(table_paths, f"{trace_format}.runtime")
    return steps, kernels, runtime


def _limit_table(
    name: str,
    table_paths: Mapping[str, pathlib.Path],
    config: models.AnalysisConfig,
    needed: set[str],
) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    """Limits a table of one trial the way the aspects will.

    The open table session keeps the table and the slice, so the aspects
    don't read or slice it again.

    Returns:
        All rows and those that are left; None if the trial has no such table.
    """
    trace_format = first_format(table_paths, name)
    if trace_format is None:
        return None
    rows = cache.read_table(table_paths[f"{trace_format}.{name}"])
    if name == "cpu_functions":
        if config.ranks is None or "rank" not in rows.columns:
            return rows, rows
        return rows, rows.filter(pl.col("rank").is_in(list(config.ranks)))
    steps_path = table_paths.get(f"{trace_format}.steps")
    steps = cache.read_table(steps_path) if steps_path else None
    if name == "network_ops":
        return rows, slice_network_ops(steps, rows, config)
    if steps is None:
        steps = pl.DataFrame(schema=table_schemas.STEPS)
    kernels = pl.DataFrame()
    if "kernels" in needed:
        kernels = _read_if_present(table_paths, f"{trace_format}.kernels")
    left = slice_steps_and_kernels(steps, kernels, config)
    return rows, left[0] if name == "steps" else left[1]


def _ids(rows: pl.DataFrame, column: str) -> set[int]:
    return set(rows[column].drop_nulls().unique().to_list())


def _ranks_and_devices(
    table_paths: Mapping[str, pathlib.Path],
    config: models.AnalysisConfig,
    needed: set[str],
) -> dict[str, set[int]]:
    """Returns the ranks of one trial, and the devices of the requested ranks.

    Returns:
        The numbers by option name, without the options that don't apply: no
        table has the column, the tables have no rows that could have a rank,
        or the trial has none of the requested ranks.
    """
    found: dict[str, set[int]] = {}
    for name in _LIMITED_TABLES:
        trace_format = first_format(table_paths, name)
        if name not in needed or trace_format is None:
            continue
        rows = cache.read_table(table_paths[f"{trace_format}.{name}"])
        if config.ranks is not None and "rank" in rows.columns:
            found.setdefault("ranks", set()).update(_ids(rows, "rank"))
            rows = rows.filter(pl.col("rank").is_in(list(config.ranks)))
        if config.devices is not None and "device" in rows.columns:
            found.setdefault("devices", set()).update(_ids(rows, "device"))
    if not found.get("ranks", True):
        # Without rows, no rank could be found.
        del found["ranks"]
    elif "ranks" in found and found["ranks"].isdisjoint(config.ranks or ()):
        found.pop("devices", None)
    return found


def _as_ranges(numbers: Iterable[int]) -> str:
    """Formats numbers like ``0-3, 7``."""
    ranges: list[list[int]] = []
    for number in sorted(numbers):
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ", ".join(
        str(first) if first == last else f"{first}-{last}"
        for first, last in ranges
    )


def _trials_label(group: models.TrialGroup, trials: Sequence[int]) -> str:
    """Names a group, and which of its trials if it is not all of them."""
    if len(trials) == len(group.trials):
        return group.label
    return f"{group.label} #{_as_ranges(trials)}"


def warn_about_ignored_warmup(
    groups: Sequence[models.TrialGroup],
    tables: Mapping[str, Sequence[Mapping[str, pathlib.Path]]],
    config: models.AnalysisConfig,
) -> None:
    """Warns about traces with too few steps to skip the warm-up.

    Aspects and plots slice the same table many times, so they don't warn.

    Args:
        groups: The groups of the run.
        tables: Per group id, one mapping of table key to Parquet path per
            trial.
        config: Rank and step options.
    """
    if config.warmup_steps <= 0:
        return
    for group in groups:
        trials_by_steps: dict[tuple[str, int], list[int]] = {}
        for index, table_paths in enumerate(tables[group.group_id]):
            used = (first_format(table_paths, n) for n in _STEP_LIMITED_TABLES)
            for trace_format in dict.fromkeys(used):
                path = table_paths.get(f"{trace_format}.steps")
                if trace_format is None or path is None:
                    continue
                longest = steps_on_longest_rank(cache.read_table(path), config)
                if 0 < longest <= config.warmup_steps:
                    trials_by_steps.setdefault(
                        (trace_format, longest), []
                    ).append(index)
        for (trace_format, longest), trials in trials_by_steps.items():
            log.warn(
                "slice.warmup_ignored",
                "%s: --warmup-steps=%d but a rank has at most %d step(s) "
                "(no NVTX step markers?); nothing was skipped.",
                _trials_label(group, trials),
                config.warmup_steps,
                longest,
                group=group.label,
                trials=trials,
                format=trace_format,
                warmup_steps=config.warmup_steps,
                steps_on_longest_rank=longest,
            )


def warn_about_missing(
    groups: Sequence[models.TrialGroup],
    tables: Mapping[str, Sequence[Mapping[str, pathlib.Path]]],
    config: models.AnalysisConfig,
    needed: set[str],
) -> None:
    """Warns about requested ranks and devices that a trace has no data for.

    Their metrics are 0, which looks like a result. Call it like
    :func:`log_limits`.

    Args:
        groups: The groups of the run.
        tables: Per group id, one mapping of table key to Parquet path per
            trial.
        config: Rank and device options; without them, nothing is read.
        needed: Bare names of the tables that the aspects of the run need.
    """
    requested = {"ranks": config.ranks, "devices": config.devices}
    if not any(requested.values()):
        return
    for group in groups:
        trials_by_gap: dict[
            tuple[str, tuple[int, ...], tuple[int, ...]], list[int]
        ] = {}
        for index, table_paths in enumerate(tables[group.group_id]):
            found = _ranks_and_devices(table_paths, config, needed)
            for option, present in found.items():
                absent = sorted(set(requested[option] or ()) - present)
                if absent:
                    shown = sorted(number for number in present if number >= 0)
                    gap = (option, tuple(absent), tuple(shown))
                    trials_by_gap.setdefault(gap, []).append(index)
        for (option, missing, others), trials in trials_by_gap.items():
            within_ranks = option == "devices" and config.ranks is not None
            log.warn(
                "slice.missing",
                "%s: --%s asks for %s, but %s %s",
                _trials_label(group, trials),
                option,
                _as_ranges(missing),
                "the requested ranks have" if within_ranks else "the trace has",
                _as_ranges(others) or "none",
                group=group.label,
                option=option,
                missing=missing,
                present=others,
                trials=trials,
            )


def log_limits(
    groups: Sequence[models.TrialGroup],
    tables: Mapping[str, Sequence[Mapping[str, pathlib.Path]]],
    config: models.AnalysisConfig,
    needed: set[str],
) -> None:
    """Logs what the rank, device and step options leave of each group.

    Call it in a table session, before the aspects run. It only reads tables
    that they read too.

    Args:
        groups: The groups of the run.
        tables: Per group id, one mapping of table key to Parquet path per
            trial.
        config: Rank, device and step options; without any, nothing is logged.
        needed: Bare names of the tables that the aspects of the run need.
    """
    limits = {
        "ranks": config.ranks,
        "devices": config.devices,
        "warmup_steps": config.warmup_steps or None,
        "max_steps": config.max_steps,
    }
    given = [name for name, value in limits.items() if value is not None]
    if not given or not _log.is_enabled(logging.INFO):
        return
    names = [name for name in _LIMITED_TABLES if name in needed]
    if not names:
        _log.warning(
            "slice.not_applied",
            "no aspect of this run uses a table that these options apply to",
            options=given,
        )
        return
    for group in groups:
        before: collections.Counter[str] = collections.Counter()
        after: collections.Counter[str] = collections.Counter()
        for trial, table_paths in enumerate(tables[group.group_id]):
            for name in names:
                limited = _limit_table(name, table_paths, config, needed)
                if limited is None:
                    continue
                rows, left = limited
                before[name] += rows.height
                after[name] += left.height
                _log.debug(
                    "slice.table",
                    "rows of a table that these options leave",
                    group=group.label,
                    trial=trial,
                    table=name,
                    rows_before=rows.height,
                    rows_after=left.height,
                )
        if not before:
            continue
        _log.info(
            "slice.done",
            "rows that the rank, device and step options leave",
            group=group.label,
            table_rows_before=dict(before),
            table_rows_after=dict(after),
        )


def step_of(times_ns: np.ndarray, steps: pl.DataFrame | None) -> np.ndarray:
    """Returns the innermost step that contains each time, or -1.

    Steps can nest or overlap. The innermost one is the latest to start among
    those still open at the time.

    Args:
        times_ns: The times to look up.
        steps: Step ranges with ``step``, ``start_ns`` and ``end_ns``, or None
            for a trace without step markers, which is all step 0.

    Returns:
        One step number per time; -1 outside every step.
    """
    if steps is None:
        return np.zeros(len(times_ns), dtype=np.int32)
    if steps.is_empty():
        return np.full(len(times_ns), -1, dtype=np.int32)
    ranges = intervals.build_thread_ranges_arrays(
        steps["start_ns"].to_numpy(),
        steps["end_ns"].to_numpy(),
        np.arange(steps.height),
    )
    rows = intervals.innermost_range(ranges, times_ns)
    # Row -1 (no step) indexes the trailing -1.
    return np.append(steps["step"].to_numpy(), [-1])[rows].astype(np.int32)
