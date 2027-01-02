"""The engine: ingests trial groups, runs the aspects, gates and diagnoses.

``run_comparison`` turns pre-built groups and a config into a report; the
entry points in ``cta.api`` build those from paths.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Sequence
from concurrent import futures
import contextvars
import dataclasses
import logging
import os
import pathlib
from typing import Any, Literal

from cta import cost
from cta import diagnosis
from cta import gating
from cta import log
from cta import models
from cta import plugins
from cta.analysis import step_slicing
from cta.aspects.distributed import graph_tables
from cta.ingest import cache

_log = log.get_logger(__name__)


def _log_run(
    groups: Sequence[models.TrialGroup], config: models.AnalysisConfig
) -> None:
    """Logs the inputs and options of a run."""
    options = {
        field.name: getattr(config, field.name)
        for field in dataclasses.fields(config)
        if field.name != "cache_dir"
    }
    _log.info("config.resolved", "options of this run", **options)
    for name in ("aspects", "ranks", "devices"):
        if options[name] is not None and not options[name]:
            _log.warning(
                "config.empty_list",
                "an empty list selects nothing; leave the option out to "
                "select all",
                option=name,
            )
    _log.debug(
        "cache.root", "cache folder", folder=str(config.cache_dir.absolute())
    )
    _log.info(
        "run.groups",
        "comparing %s" if len(groups) > 1 else "analysing %s",
        " with ".join(str(group.label) for group in groups),
        groups=[
            {
                "label": group.label,
                "trials": len(group.trials),
                "formats": sorted(group.formats),
            }
            for group in groups
        ],
    )
    if not _log.is_enabled(logging.INFO):
        return
    adapters = plugins.ADAPTERS.third_party()
    aspects = plugins.ASPECTS.third_party()
    if adapters or aspects:
        _log.info(
            "run.plugins",
            "plugins from other packages",
            plugin_adapters=adapters,
            plugin_aspects=aspects,
        )


def _trial_name(group: models.TrialGroup, index: int) -> str:
    return f"{group.label}" + (f" #{index}" if len(group.trials) > 1 else "")


def _warning_labels(
    groups: Sequence[models.TrialGroup],
) -> dict[tuple[str, int], str]:
    """Names the trials that share a file name with another trial.

    Returns:
        The label for warnings about a trial, by group id and trial index.
    """
    names_by_trial = {
        (group.group_id, index): {
            path.name
            for artifact in trial.artifacts.values()
            for path in artifact.paths
        }
        for group in groups
        for index, trial in enumerate(group.trials)
    }
    uses = collections.Counter(
        name for names in names_by_trial.values() for name in names
    )
    return {
        (group.group_id, index): _trial_name(group, index)
        for group in groups
        for index in range(len(group.trials))
        if any(uses[name] > 1 for name in names_by_trial[group.group_id, index])
    }


def ingest_group_tables(
    groups: Sequence[models.TrialGroup],
    store: cache.CacheStore,
) -> dict[str, list[dict[str, pathlib.Path]]]:
    """Ingests (or fetches from the cache) every artifact of every group.

    Each trial's tables from all of its formats are merged into one map.
    Every table appears under ``<format>.<table>`` and under its bare name;
    when several formats have a table with the same bare name, the first
    format's table keeps it.
    """
    label_by_id = {group.group_id: group.label for group in groups}
    jobs: list[tuple[str, int, str, models.TraceArtifact]] = []
    for group in groups:
        for trial_idx, trial in enumerate(group.trials):
            for trace_format, artifact in trial.artifacts.items():
                jobs.append((group.group_id, trial_idx, trace_format, artifact))

    # Pre-resolve adapters on main thread so registry loading is serialized.
    resolved_jobs = [
        (gid, tidx, fmt, artifact, plugins.ADAPTERS[fmt])
        for gid, tidx, fmt, artifact in jobs
    ]

    labels = _warning_labels(groups)

    def ingest(
        gid: str,
        tidx: int,
        artifact: models.TraceArtifact,
        adapter: plugins.TraceAdapter,
    ) -> dict[str, pathlib.Path]:
        with log.fields(group=label_by_id[gid], trial=tidx):
            return store.get_or_ingest(
                artifact, adapter, warning_label=labels.get((gid, tidx), "")
            )

    results_by_job: list[dict[str, pathlib.Path]]
    workers = min(len(resolved_jobs), max(1, os.cpu_count() or 1))
    if workers > 1:
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    contextvars.copy_context().run,
                    ingest,
                    gid,
                    tidx,
                    artifact,
                    adapter,
                )
                for gid, tidx, _, artifact, adapter in resolved_jobs
            ]
            results_by_job = [fut.result() for fut in futs]
    else:
        results_by_job = [
            ingest(gid, tidx, artifact, adapter)
            for gid, tidx, _, artifact, adapter in resolved_jobs
        ]

    tables_by_group: dict[str, list[dict[str, pathlib.Path]]] = {
        group.group_id: [{} for _ in group.trials] for group in groups
    }
    sources: dict[tuple[str, int, str], str] = {}
    for (gid, tidx, fmt, _, _), format_tables in zip(
        resolved_jobs, results_by_job, strict=True
    ):
        merged = tables_by_group[gid][tidx]
        shared = [name for name in format_tables if name in merged]
        if shared:
            _log.debug(
                "tables.shadowed",
                "the short names of these tables stand for another format",
                group=label_by_id[gid],
                trial=tidx,
                format=fmt,
                instead={name: sources[gid, tidx, name] for name in shared},
            )
        for table_name, table_path in format_tables.items():
            merged[f"{fmt}.{table_name}"] = table_path
            merged.setdefault(table_name, table_path)
            sources.setdefault((gid, tidx, table_name), fmt)
    _log_same_traces(groups, tables_by_group)
    return tables_by_group


def _log_same_traces(
    groups: Sequence[models.TrialGroup],
    tables: dict[str, list[dict[str, pathlib.Path]]],
) -> None:
    """Logs which trials got all tables from the same cache entries."""
    users: dict[frozenset[pathlib.Path], list[str]] = {}
    for group in groups:
        for index, table_paths in enumerate(tables[group.group_id]):
            users.setdefault(frozenset(table_paths.values()), []).append(
                _trial_name(group, index)
            )
    for paths, names in users.items():
        if paths and len(names) > 1:
            _log.warning(
                "ingest.same_trace",
                "these have the same trace files",
                trial_names=names,
            )


def _log_formats(
    groups: Sequence[models.TrialGroup],
    tables: dict[str, list[dict[str, pathlib.Path]]],
    needed: set[str],
) -> None:
    """Logs which format is used when a trial has a table in several."""
    formats_by_table = {
        "steps": step_slicing.TIMELINE_FORMATS,
        "kernels": step_slicing.TIMELINE_FORMATS,
        "network_ops": step_slicing.TIMELINE_FORMATS,
        "nodes": graph_tables.FORMATS,
    }
    for group in groups:
        trials_by_choice: dict[tuple[tuple[str, tuple[str, ...]], ...], Any]
        trials_by_choice = {}
        for index, table_paths in enumerate(tables[group.group_id]):
            found = {
                name: tuple(f for f in formats if f"{f}.{name}" in table_paths)
                for name, formats in formats_by_table.items()
                if name in needed
            }
            choice = tuple((n, f) for n, f in found.items() if len(f) > 1)
            trials_by_choice.setdefault(choice, []).append(index)
        for choice, trials in trials_by_choice.items():
            if choice:
                _log.info(
                    "tables.chosen",
                    "several formats have the same table; the first is used",
                    group=group.label,
                    trials=trials,
                    formats=dict(choice),
                )


def common_tables(
    tables: dict[str, list[dict[str, pathlib.Path]]],
) -> set[str]:
    """Returns bare table names present in every trial of every group."""
    trial_table_sets = [
        {key for key in trial_tables if "." not in key}
        for group_trials in tables.values()
        for trial_tables in group_trials
    ]
    if not trial_table_sets:
        return set()
    return set.intersection(*trial_table_sets)


def _log_tables(
    groups: Sequence[models.TrialGroup],
    tables: dict[str, list[dict[str, pathlib.Path]]],
    shared: set[str],
) -> None:
    """Logs which tables every trial has, and who lacks the others."""
    if not _log.is_enabled(logging.DEBUG):
        return
    trials = [
        (_trial_name(group, index), table_paths)
        for group in groups
        for index, table_paths in enumerate(tables[group.group_id])
    ]
    names = {name for _, paths in trials for name in paths if "." not in name}
    _log.debug(
        "tables.shared",
        "tables that every trial has",
        shared=sorted(shared),
        missing_trials={
            name: [trial for trial, paths in trials if name not in paths]
            for name in sorted(names - shared)
        },
    )


def _format_matches(
    formats: set[str],
    required_formats: tuple[str, ...],
    any_of_formats: bool,
) -> bool:
    """Returns whether ``formats`` satisfies an aspect's format requirement."""
    required = set(required_formats)
    if any_of_formats:
        return bool(formats & required)
    return required.issubset(formats)


def _tables_match(
    available_tables: set[str],
    required_tables: tuple[str, ...],
    any_of_tables: bool,
) -> bool:
    """Returns whether ``available_tables`` satisfies an aspect's tables."""
    required = set(required_tables)
    if any_of_tables:
        return bool(available_tables & required)
    return required.issubset(available_tables)


def _need(kind: str, names: tuple[str, ...], any_of: bool) -> str:
    quantity = "one of the" if any_of and len(names) > 1 else "the"
    return f"needs {quantity} {kind}(s) {', '.join(map(str, names))}"


def select_aspects(
    common_formats: set[str],
    requested: tuple[str, ...] | None,
    *,
    group_formats: Sequence[set[str]] | None = None,
    shared_tables: set[str] | None = None,
) -> list[str]:
    """Returns the registered aspects to run, in registration order."""
    selected: list[str] = []
    reasons: dict[str, str] = {}
    for name, aspect in plugins.ASPECTS.items():
        if requested is not None and name not in requested:
            reasons[name] = "not requested"
            continue
        if requested is None and not aspect.default_enabled:
            reasons[name] = "only runs when requested"
            continue
        req_tables = getattr(aspect, "required_tables", ())
        any_tables = getattr(aspect, "any_of_tables", False)
        if shared_tables is not None and req_tables:
            per_group = group_formats or (common_formats,)
            formats_ok = all(
                _format_matches(
                    g_formats,
                    aspect.required_formats,
                    aspect.any_of_formats,
                )
                for g_formats in per_group
            )
            tables_ok = _tables_match(shared_tables, req_tables, any_tables)
        else:
            tables_ok = True
            formats_ok = _format_matches(
                common_formats,
                aspect.required_formats,
                aspect.any_of_formats,
            )
        if formats_ok and tables_ok:
            selected.append(name)
        elif not formats_ok:
            reasons[name] = _need(
                "format", aspect.required_formats, aspect.any_of_formats
            )
        else:
            reasons[name] = _need("table", req_tables, any_tables)
    _log.info(
        "aspects.selected",
        "running %d of %d aspect(s)",
        len(selected),
        len(selected) + len(reasons),
        selected=selected,
    )
    _log.debug("aspects.skipped", "why aspects don't run", reasons=reasons)
    if requested is not None:
        missing = [name for name in requested if name not in selected]
        if missing:
            raise ValueError(
                f"Requested aspects {missing} not applicable to "
                f"common formats {sorted(common_formats)}"
                + (
                    f" and common tables {sorted(shared_tables)}"
                    if shared_tables is not None
                    else ""
                )
            )
    return selected


def _describe_shared(pairs: Iterable[tuple[str, str]]) -> str:
    """Lists the names given more than once, each with its users."""
    users_by_name: dict[str, list[str]] = {}
    for name, user in pairs:
        users_by_name.setdefault(name, []).append(user)
    return "; ".join(
        f"'{name}' is used by {', '.join(users)}"
        for name, users in users_by_name.items()
        if len(users) > 1
    )


def _check_distinct_groups(groups: Sequence[models.TrialGroup]) -> None:
    """Raises ValueError if two groups share an id or a label.

    Tables are looked up by group id, so a shared id would give both groups
    the tables of the last one. Labels name columns in comparisons.
    """
    shared_ids = _describe_shared((g.group_id, g.label) for g in groups)
    if shared_ids:
        raise ValueError(f"Group ids must be unique: {shared_ids}")
    shared_labels = _describe_shared((g.label, g.group_id) for g in groups)
    if shared_labels:
        raise ValueError(f"Group labels must be unique: {shared_labels}")


def _check_step_limits(config: models.AnalysisConfig) -> None:
    """Raises ValueError if a step option is out of range."""
    if config.warmup_steps < 0:
        raise ValueError(
            f"warmup_steps must be >= 0, got {config.warmup_steps}"
        )
    if config.max_steps is not None and config.max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {config.max_steps}")


def _run_aspect(
    name: str,
    groups: tuple[models.TrialGroup, ...],
    tables: dict[str, list[dict[str, pathlib.Path]]],
    config: models.AnalysisConfig,
) -> models.AspectResult:
    with (
        log.fields(aspect=name),
        _log.debug_span("aspect.run", "aspect") as span,
    ):
        result = plugins.ASPECTS[name].run(groups, tables, config)
        if _log.is_enabled(logging.DEBUG):
            is_dict = isinstance(result.details, dict)
            span.set(
                rows=result.summary.height,
                details=list(result.details) if is_dict else None,
            )
        return result


def _run_aspects(
    names: Sequence[str],
    groups: tuple[models.TrialGroup, ...],
    tables: dict[str, list[dict[str, pathlib.Path]]],
    config: models.AnalysisConfig,
) -> dict[str, models.AspectResult]:
    """Runs the aspects in parallel and returns those with a result."""
    workers = min(len(names), max(1, os.cpu_count() or 1))
    with _log.span("analysis.run", "analysis with %d aspect(s)", len(names)):
        if workers > 1:
            with futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(
                        contextvars.copy_context().run,
                        _run_aspect,
                        name,
                        groups,
                        tables,
                        config,
                    )
                    for name in names
                ]
                outcomes = [fut.result() for fut in futs]
        else:
            outcomes = [
                _run_aspect(name, groups, tables, config) for name in names
            ]
    results: dict[str, models.AspectResult] = {}
    for name, result in zip(names, outcomes, strict=True):
        if not result.summary.is_empty() or result.details:
            results[name] = result
            continue
        log_empty = _log.info if config.aspects is None else _log.warning
        log_empty(
            "aspect.empty", "no result, so not in the report", aspect=name
        )
    return results


def _log_gates(
    config: models.AnalysisConfig,
    missing: Sequence[str],
    unchecked: Sequence[str],
    unchecked_metrics: Sequence[str],
    violations: Sequence[models.GateViolation],
) -> None:
    """Logs what became of the gates, above all those not checked."""
    if missing:
        _log.warning(
            "gates.missing",
            "gates not checked, because no aspect reports them",
            metrics=list(missing),
        )
    if unchecked:
        _log.warning(
            "gates.unchecked",
            "gates not checked, because there is no change to check",
            details=list(unchecked),
        )
    if config.gates:
        failed = sorted({violation.metric for violation in violations})
        _log.info(
            "gates.done",
            "%d of %d gate(s) failed",
            len(failed),
            len(config.gates),
            failed_metrics=failed,
            unchecked_metrics=[*missing, *unchecked_metrics],
        )


def run_comparison(
    groups: Sequence[models.TrialGroup],
    config: models.AnalysisConfig | None = None,
) -> models.Report:
    """Analyses one group or compares several groups.

    Args:
        groups: The groups, baseline first. Their ids and labels must be unique.
        config: The analysis options; None uses the defaults.

    Returns:
        The report.

    Raises:
        ValueError: There are no groups, two groups share an id or label, the
            groups have no trace format or tables in common, a step option
            is out of range, a requested aspect does not apply, or a gate
            metric is not reported and ``allow_missing_gates`` is False.
    """
    if not groups:
        raise ValueError("Analysis requires at least 1 trace group")
    _check_distinct_groups(groups)
    config = config or models.AnalysisConfig()
    _check_step_limits(config)
    _log_run(groups, config)
    group_tuple = tuple(groups)
    common_formats = set.intersection(*(g.formats for g in group_tuple))
    per_group_formats = [g.formats for g in group_tuple]

    store = cache.CacheStore(config.cache_dir)
    with cache.table_session():
        tables = ingest_group_tables(group_tuple, store)
        shared_tables = common_tables(tables)
        _log_tables(group_tuple, tables, shared_tables)
        aspect_names = select_aspects(
            common_formats,
            config.aspects,
            group_formats=per_group_formats,
            shared_tables=shared_tables,
        )
        if not common_formats and not aspect_names:
            formats_by_group = {
                group.label: sorted(group.formats) for group in group_tuple
            }
            raise ValueError(
                "Traces share no supported/common trace format. "
                f"Found: {formats_by_group}"
            )
        if not aspect_names and config.aspects is None:
            formats_by_group = {
                group.label: sorted(group.formats) for group in group_tuple
            }
            raise ValueError(
                "Traces share no compatible tables for analysis. "
                f"Found formats: {formats_by_group}, "
                f"common tables: {sorted(shared_tables)}"
            )
        needed = {
            table
            for name in aspect_names
            for table in getattr(plugins.ASPECTS[name], "required_tables", ())
        }
        _log_formats(group_tuple, tables, needed)
        step_slicing.log_limits(group_tuple, tables, config, needed)
        step_slicing.warn_about_missing(group_tuple, tables, config, needed)
        step_slicing.warn_about_ignored_warmup(group_tuple, tables, config)
        results = _run_aspects(aspect_names, group_tuple, tables, config)

    mode: Literal["single", "pair", "multi"]
    if len(group_tuple) == 1:
        mode = "single"
    elif len(group_tuple) == 2:
        mode = "pair"
    else:
        mode = "multi"
    diagnoses = diagnosis.diagnose_bottleneck_shifts(group_tuple, results)
    violations: list[models.GateViolation] = []
    if len(group_tuple) >= 2:
        labels = [group.label for group in group_tuple]
        missing = gating.missing_gate_metrics(results, config.gates)
        if missing and not config.allow_missing_gates:
            raise ValueError(
                f"Gate metrics not found in report: {missing} "
                "(typo, or the aspect that reports them did not run). "
                "Use --allow-missing-gates / allow_missing_gates=True "
                "to ignore."
            )
        unchecked = gating.unevaluated_gate_details(
            results, config.gates, labels
        )
        if unchecked and not config.allow_missing_gates:
            raise ValueError(
                "Gate metrics without a change to check: "
                + "; ".join(unchecked)
                + ". Use --allow-missing-gates / allow_missing_gates=True "
                "to ignore."
            )
        violations = gating.evaluate_gates(results, config.gates, labels)
        _log_gates(
            config,
            missing,
            unchecked,
            gating.unevaluated_gate_metrics(results, config.gates, labels),
            violations,
        )
    elif config.gates:
        _log.warning(
            "gates.not_evaluated",
            "the gates are not checked, because there is only one group",
        )
    report = models.Report(
        mode=mode,
        groups=group_tuple,
        aspects=results,
        diagnoses=diagnoses,
        violations=violations,
        sources=tables,
        config=config,
    )
    report.violations = cost.with_costs(report)
    return report
