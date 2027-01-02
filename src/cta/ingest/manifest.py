"""Loads a YAML or TOML experiment manifest into trial groups and config."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import glob
import pathlib
import tomllib
from typing import Any

import yaml

from cta import cost
from cta import gating
from cta import log
from cta import models
from cta.ingest import discovery

_log = log.get_logger(__name__)


def _as_list(value: Any, key: str) -> list[Any]:
    """Returns a manifest list, rejecting other shapes."""
    if not isinstance(value, list):
        raise ValueError(f"Manifest {key} must be a list")
    return value


def _as_mapping(value: Any, key: str) -> dict[str, Any]:
    """Returns a manifest mapping, rejecting other shapes."""
    if not isinstance(value, dict):
        raise ValueError(f"Manifest {key} must be a mapping")
    return value


def _as_int(value: Any, key: str) -> int:
    """Converts a manifest integer and identifies invalid input."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Manifest {key} must be an integer") from exc


def _as_float(value: Any, key: str) -> float:
    """Converts a manifest number and identifies invalid input."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Manifest {key} must be a number") from exc


def _optional_int(section: dict[str, Any], key: str) -> int | None:
    """Returns ``section[key]`` as an int, or None if absent or null."""
    return (
        _as_int(section[key], f"config.{key}")
        if section.get(key) is not None
        else None
    )


def _optional_int_tuple(
    section: dict[str, Any], key: str
) -> tuple[int, ...] | None:
    """Returns ``section[key]`` as a tuple of ints, or None if absent/null."""
    if section.get(key) is None:
        return None
    values = _as_list(section[key], f"config.{key}")
    return tuple(
        _as_int(value, f"config.{key}[{idx}]")
        for idx, value in enumerate(values)
    )


def _trial_path(base_dir: pathlib.Path, trial_spec: Any) -> pathlib.Path:
    """Returns a trial path, resolving relative ones against ``base_dir``.

    Only ``trial_spec`` can be a glob, so the glob characters in ``base_dir``
    are escaped when it is one.

    Raises:
        FileNotFoundError: The path is not a glob and does not exist.
    """
    spec_text = str(trial_spec)
    trial_path = base_dir / spec_text
    if trial_path.exists():
        return trial_path
    if glob.escape(spec_text) == spec_text:
        raise FileNotFoundError(f"Trace path does not exist: {trial_path}")
    return pathlib.Path(glob.escape(str(base_dir))) / spec_text


def _cost_inputs(
    section: Any, options: Mapping[str, Any]
) -> models.CostInputs | None:
    """Merges ``config.cost`` with options that take precedence over it.

    Raises:
        ValueError: ``section`` is not a mapping, or the merged values are
            incomplete or invalid.
    """
    if section is None:
        section = {}
    if not isinstance(section, dict):
        raise ValueError(
            "Manifest 'cost' must be a mapping with cost_per_gpu_hour, gpus "
            f"and hours_per_month, got {section!r}"
        )
    given = {
        name: value for name, value in options.items() if value is not None
    }
    return cost.inputs_from_options(section | given)


def load_manifest(
    path: str | pathlib.Path,
    *,
    cost_options: Mapping[str, Any] | None = None,
    read_cost: bool = True,
) -> tuple[tuple[models.TrialGroup, ...], models.AnalysisConfig]:
    """Loads a manifest that lists the groups to compare and the options.

    The file is TOML when its suffix is ``.toml``, else YAML. Each entry of
    ``groups`` names its traces with ``path`` (one trial) or ``trials``
    (several); relative paths and ``config.cache_dir`` are resolved
    against the manifest's directory. With several trials, trial ``i`` is
    labelled ``<label>#<i>``. Null config options use the same defaults as
    omitted options. A gate threshold can include a trailing percent sign.

    Args:
        path: The manifest file.
        cost_options: ``CostInputs`` fields that replace or complete those
            under ``config.cost``; None means not given.
        read_cost: If False, ``config.cost`` is ignored, for callers that
            show no costs.

    Returns:
        The trial groups, in manifest order, and the compare config.

    Raises:
        FileNotFoundError: A trial path does not exist or its glob matches
            no file.
        ValueError: The YAML or TOML syntax is invalid, a group or
            config option has an invalid shape or value, a top-level or
            config key is unknown, a group has neither ``path`` nor
            ``trials``, or ``config.cost`` is incomplete or invalid.
    """
    manifest_path = pathlib.Path(path).resolve()
    base_dir = manifest_path.parent
    raw_text = manifest_path.read_text(encoding="utf-8")
    try:
        manifest: Any = (
            tomllib.loads(raw_text)
            if manifest_path.suffix.lower() == ".toml"
            else yaml.safe_load(raw_text)
        )
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict) or "groups" not in manifest:
        raise ValueError(
            f"Manifest {manifest_path} must define a top-level 'groups' list"
        )

    stray = [str(key) for key in manifest if key not in ("groups", "config")]
    if stray:
        raise ValueError(
            f"Unknown manifest key(s): {', '.join(stray)}. Only 'groups' and "
            "'config' are allowed at the top level"
        )

    groups: list[models.TrialGroup] = []
    for group_idx, raw_entry in enumerate(
        _as_list(manifest["groups"], "groups")
    ):
        group_key = f"groups[{group_idx}]"
        entry = _as_mapping(raw_entry, group_key)
        group_id = (
            f"group_{group_idx}"
            if entry.get("id") is None
            else str(entry["id"])
        )
        label = group_id if entry.get("label") is None else str(entry["label"])
        tags = (
            _as_mapping(entry["tags"], f"{group_key}.tags")
            if entry.get("tags") is not None
            else {}
        )
        trial_specs = (
            _as_list(entry["trials"], f"{group_key}.trials")
            if entry.get("trials") is not None
            else []
        )
        if not trial_specs and "path" in entry:
            trial_specs = [entry["path"]]
        if not trial_specs:
            raise ValueError(
                f"Manifest group '{label}' must specify 'path' or 'trials'"
            )
        has_many_trials = len(trial_specs) > 1
        bundles = tuple(
            discovery.resolve_bundle(
                _trial_path(base_dir, trial_spec),
                label=f"{label}#{trial_idx}" if has_many_trials else label,
                metadata=tags,
            )
            for trial_idx, trial_spec in enumerate(trial_specs)
        )
        groups.append(
            models.TrialGroup(
                group_id=group_id, label=label, trials=bundles, tags=tags
            )
        )

    options = manifest.get("config")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("Manifest 'config' must be a mapping")
    names = [field.name for field in dataclasses.fields(models.AnalysisConfig)]
    unknown = [str(key) for key in options if key not in names]
    if unknown:
        raise ValueError(
            f"Unknown config option(s): {', '.join(unknown)}. "
            f"Available: {', '.join(names)}"
        )
    config_section = {
        key: value for key, value in options.items() if value is not None
    }
    aspects = (
        tuple(_as_list(config_section["aspects"], "config.aspects"))
        if "aspects" in config_section
        else None
    )
    gates = {
        str(metric): gating.parse_gate_threshold(str(metric), str(threshold))
        for metric, threshold in _as_mapping(
            config_section.get("gates", {}), "config.gates"
        ).items()
    }
    cache_path = config_section.get("cache_dir", ".cta_cache")
    if not isinstance(cache_path, str):
        raise ValueError("Manifest config.cache_dir must be a path string")
    cache_dir = base_dir / cache_path
    cost_inputs = (
        _cost_inputs(config_section.get("cost"), cost_options or {})
        if read_cost
        else None
    )

    allow_missing_gates = config_section.get("allow_missing_gates")
    if allow_missing_gates is None:
        allow_missing_gates = False
    if not isinstance(allow_missing_gates, bool):
        raise ValueError(
            "Manifest config.allow_missing_gates must be a boolean, "
            f"got {allow_missing_gates!r}"
        )

    config = models.AnalysisConfig(
        aspects=aspects,
        warmup_steps=_as_int(
            config_section.get("warmup_steps", 0), "config.warmup_steps"
        ),
        max_steps=_optional_int(config_section, "max_steps"),
        gates=gates,
        allow_missing_gates=allow_missing_gates,
        collective_algorithm=str(
            config_section.get("collective_algorithm", "ring")
        ),
        alpha=_as_float(config_section.get("alpha", 0.05), "config.alpha"),
        ranks=_optional_int_tuple(config_section, "ranks"),
        devices=_optional_int_tuple(config_section, "devices"),
        scope_depth=_optional_int(config_section, "scope_depth"),
        cache_dir=cache_dir,
        cost=cost_inputs,
    )
    _log.info(
        "manifest.loaded",
        "read the manifest",
        name=manifest_path.name,
        labels=[group.label for group in groups],
        options=sorted(config_section),
        without_value=sorted(set(options) - set(config_section)),
    )
    return tuple(groups), config
