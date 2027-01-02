"""Regression tests for the CLI and the SDK entry points behind it.

Covers gate parsing and unknown-gate handling, version reporting, the `list`
command, machine-readable JSON output, exports, manifest overrides, cache
hits for copied traces, group immutability, and DAG cycle warnings.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

import pytest
from typer import testing

import cta
from cta import gating
from cta.cli import app as cli_app
from tests._fixtures import chakra
from tests._fixtures import kineto
from tests._fixtures import trtexec

cli_runner = testing.CliRunner()

# Baseline run directory, candidate run directory and cache directory.
ChakraPair = tuple[pathlib.Path, pathlib.Path, pathlib.Path]


@pytest.fixture(scope="module")
def chakra_pair(tmp_path_factory: pytest.TempPathFactory) -> ChakraPair:
    """Writes two 4-rank Chakra-ET runs shared by the tests of this module.

    Args:
        tmp_path_factory: Pytest's factory for module-scoped temp dirs.

    Returns:
        The baseline run directory, the candidate run directory (twice the
        all-reduce traffic and a straggler on rank 2) and a cache directory.
    """
    root = tmp_path_factory.mktemp("review")
    baseline_dir, candidate_dir = root / "a", root / "b"
    chakra.write_run(
        baseline_dir, world_size=4, compute_us=800, allreduce_bytes=400_000
    )
    chakra.write_run(
        candidate_dir,
        world_size=4,
        compute_us=800,
        allreduce_bytes=800_000,
        straggler_rank=2,
        straggler_factor=1.8,
    )
    return baseline_dir, candidate_dir, root / "cache"


def test_manifest_rejects_duplicate_group_labels(
    chakra_pair: ChakraPair, tmp_path: pathlib.Path
) -> None:
    baseline, candidate, cache_dir = chakra_pair
    manifest = tmp_path / "sweep.yaml"
    manifest.write_text(
        "groups:\n"
        f"  - {{id: a, label: shared, path: {json.dumps(str(baseline))}}}\n"
        f"  - {{id: b, label: shared, path: {json.dumps(str(candidate))}}}\n"
    )

    result = cli_runner.invoke(
        cli_app.app,
        ["compare", "--manifest", str(manifest), "--cache-dir", str(cache_dir)],
    )

    assert result.exit_code == 2
    assert "labels must be unique: 'shared' is used by a, b" in result.output


@pytest.mark.parametrize(
    "labels",
    ["module", "x,delta", "x,x_count", "x,name", "x,module", "x,module,y"],
)
def test_cpu_cli_rejects_entity_column_collisions(
    labels: str, tmp_path: pathlib.Path
) -> None:
    captures = (
        pathlib.Path(__file__).resolve().parents[1]
        / "data_real/i/cprofile/resnet/ranks4"
    )
    group_labels = labels.split(",")
    runs = [captures / f"rank{i}" for i in range(1, len(group_labels) + 1)]
    if not all(run.is_dir() for run in runs):
        pytest.skip("Public cProfile captures not downloaded")
    command = "analyze" if len(group_labels) == 1 else "compare"
    option = "--label" if command == "analyze" else "--labels"
    result = cli_runner.invoke(
        cli_app.app,
        [
            command,
            *(str(run) for run in runs),
            "--aspects",
            "cpu",
            "--format",
            "json",
            option,
            labels,
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 2
    assert "ambiguous columns" in result.output
    assert group_labels[min(1, len(group_labels) - 1)] in result.output
    assert "Traceback" not in result.output


def test_parse_gate_spec_rejects_non_numeric() -> None:
    with pytest.raises(ValueError, match="not a number"):
        gating.parse_gate_spec("p99:abc%")


def test_unknown_gate_metric_fails_unless_allowed(
    chakra_pair: ChakraPair,
) -> None:
    baseline_dir, candidate_dir, cache_dir = chakra_pair
    with pytest.raises(ValueError, match="no_such_metric"):
        cta.compare(
            baseline_dir,
            candidate_dir,
            gates={"no_such_metric": 5.0},
            cache_dir=cache_dir,
        )
    report = cta.compare(
        baseline_dir,
        candidate_dir,
        gates={"no_such_metric": 5.0},
        allow_missing_gates=True,
        cache_dir=cache_dir,
    )
    assert report.violations == []

    compare_args = [
        "compare",
        str(baseline_dir),
        str(candidate_dir),
        "--cache-dir",
        str(cache_dir),
        "--gate",
        "no_such_metric:+5%",
    ]
    assert cli_runner.invoke(cli_app.app, compare_args).exit_code == 2
    allowed = cli_runner.invoke(
        cli_app.app, [*compare_args, "--allow-missing-gates"]
    )
    assert allowed.exit_code == 0
    bad_gate = cli_runner.invoke(
        cli_app.app,
        ["compare", str(baseline_dir), str(candidate_dir), "--gate", "oops"],
    )
    assert bad_gate.exit_code == 2
    assert "Traceback" not in bad_gate.output


def test_version_and_module_entry() -> None:
    result = cli_runner.invoke(cli_app.app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"cta {cta.__version__}"
    assert (pathlib.Path(cta.__file__).parent / "__main__.py").exists()


def test_version_single_sourced() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    pyproject = (repo_root / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in pyproject
    citation = (repo_root / "CITATION.cff").read_text()
    assert f'version: "{cta.__version__}"' in citation
    codemeta = json.loads((repo_root / "codemeta.json").read_text())
    assert codemeta["version"] == cta.__version__


def test_list_shows_export_formats_and_plot_kinds() -> None:
    result = cli_runner.invoke(cli_app.app, ["list"])
    assert result.exit_code == 0
    compact_output = re.sub(r"\s+", "", result.output)
    for token in ("Exportformats", "markdown", "Plotkinds", "breakdown"):
        assert token in compact_output


def test_list_includes_plugin_export_formats_and_plot_kinds() -> None:
    from cta.export import writers
    from cta.viz import registry as viz_registry

    @writers.register_writer("zz_test_format")
    def _writer(report: Any, out_dir: Any) -> dict[str, Any]:
        return {}

    @viz_registry.register_plot(
        "zz_test_kind", group="overview", title="ZZ test kind"
    )
    def _kind(ctx: Any, opts: Any) -> Any:
        raise NotImplementedError

    try:
        result = cli_runner.invoke(cli_app.app, ["list"])
    finally:
        del writers.WRITERS._items["zz_test_format"]
        del viz_registry.PLOT_KINDS._items["zz_test_kind"]

    compact_output = re.sub(r"\s+", "", result.output)
    assert "zz_test_format" in compact_output
    assert "zz_test_kind" in compact_output


def test_list_shows_formats_and_aspects() -> None:
    result = cli_runner.invoke(cli_app.app, ["list"])
    assert result.exit_code == 0
    # Rich tables may wrap long names, so also search with whitespace removed.
    compact_output = re.sub(r"\s+", "", result.output)
    for token in ("chakra", "goal", "latency", "kernels"):
        assert token in compact_output or token in result.output


def test_format_json_stdout_is_pure_json(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
) -> None:
    baseline_dir, candidate_dir, cache_dir = chakra_pair
    runner_split = testing.CliRunner()
    result = runner_split.invoke(
        cli_app.app,
        [
            "compare",
            str(baseline_dir),
            str(candidate_dir),
            "--cache-dir",
            str(cache_dir),
            "--format",
            "json",
            "-o",
            str(tmp_path),
            "--export",
            "json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert {"mode", "groups", "aspects", "details", "scalars"} <= set(payload)


@pytest.mark.parametrize("command", ["analyze", "compare"])
@pytest.mark.parametrize("output_format", ["rich", "json"])
@pytest.mark.parametrize("out_dir", ["out[/v1]", "out[red]x"])
def test_cli_export_paths_render_literally(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    output_format: str,
    out_dir: str,
) -> None:
    baseline_dir, candidate_dir, cache_dir = chakra_pair
    monkeypatch.chdir(tmp_path)
    traces = [str(baseline_dir)]
    if command == "compare":
        traces.append(str(candidate_dir))
    result = cli_runner.invoke(
        cli_app.app,
        [
            command,
            *traces,
            "--cache-dir",
            str(cache_dir),
            "--format",
            output_format,
            "--out-dir",
            out_dir,
            "--export",
            "markdown",
        ],
    )
    assert result.exit_code == 0, result.output
    exported = pathlib.Path(out_dir) / "report.md"
    assert exported.is_file()
    status = result.stderr if output_format == "json" else result.stdout
    plain_status = re.sub(r"\x1b\[[0-9;]*m", "", status)
    assert f"Exported markdown: {exported}" in plain_status
    if output_format == "json":
        assert json.loads(result.stdout)["mode"] == (
            "single" if command == "analyze" else "pair"
        )


def test_export_writes_every_applicable_plot_kind(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
) -> None:
    baseline_dir, candidate_dir, cache_dir = chakra_pair
    report = cta.compare(baseline_dir, candidate_dir, cache_dir=cache_dir)
    written = report.export(tmp_path, formats=("pdf", "json"))
    pdf_keys = {key for key in written if key.startswith("pdf:")}
    assert len(pdf_keys) >= 2
    assert all(written[key].exists() for key in pdf_keys)
    exported = json.loads(written["json"].read_text())
    assert exported["details"] and exported["scalars"]


def test_manifest_mode_honors_cli_overrides(tmp_path: pathlib.Path) -> None:
    run_a_dir, run_b_dir = tmp_path / "a", tmp_path / "b"
    chakra.write_run(
        run_a_dir, world_size=2, compute_us=500, allreduce_bytes=100_000
    )
    chakra.write_run(
        run_b_dir, world_size=2, compute_us=500, allreduce_bytes=200_000
    )
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "groups:\n"
        "  - {id: a, label: A, path: a}\n"
        "  - {id: b, label: B, path: b}\n"
        "config:\n"
        "  collective_algorithm: ring\n"
    )
    result = cli_runner.invoke(
        cli_app.app,
        [
            "compare",
            "--manifest",
            str(manifest_path),
            "--collective-algorithm",
            "tree",
            "--cache-dir",
            str(tmp_path / "c"),
            str(run_a_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "ignored when --manifest" in result.output


@pytest.mark.parametrize("command", ["analyze", "compare", "plot"])
@pytest.mark.parametrize(
    ("option", "value"), [("--max-steps", "0"), ("--warmup-steps", "-1")]
)
def test_step_limits_out_of_range_are_usage_errors(
    chakra_pair: ChakraPair, command: str, option: str, value: str
) -> None:
    baseline_dir, candidate_dir, _ = chakra_pair
    traces = [str(baseline_dir)]
    if command == "compare":
        traces.append(str(candidate_dir))
    result = cli_runner.invoke(cli_app.app, [command, *traces, option, value])
    assert result.exit_code == 2
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert f"Invalid value for '{option}'" in plain_output


def test_cache_hits_for_copied_trace(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
) -> None:
    import os
    import shutil

    from cta.ingest import cache
    from cta.ingest import discovery

    original_dir, _, _ = chakra_pair
    copy_dir = tmp_path / "copy"
    shutil.copytree(original_dir, copy_dir)
    for path in copy_dir.rglob("*"):
        if path.is_file():
            # A different mtime, but identical content.
            os.utime(path, ns=(1, 1))
    original = discovery.resolve_bundle(original_dir).artifacts["chakra"]
    copied = discovery.resolve_bundle(copy_dir).artifacts["chakra"]
    original_digest = cache.compute_artifact_digest(original, "1.0")
    copied_digest = cache.compute_artifact_digest(copied, "1.0")
    assert original_digest == copied_digest


def test_compare_does_not_mutate_caller_groups(
    chakra_pair: ChakraPair,
) -> None:
    baseline_dir, _, cache_dir = chakra_pair
    first_group = cta.resolve_trial_group(baseline_dir, label="same")
    second_group = cta.resolve_trial_group(baseline_dir, label="same")
    report = cta.compare(first_group, second_group, cache_dir=cache_dir)
    assert (first_group.label, second_group.label) == ("same", "same")
    assert [group.label for group in report.groups] == ["same_0", "same_1"]


def test_dag_cycle_warns() -> None:
    import polars as pl

    from cta.analysis import dag

    nodes = pl.DataFrame(
        {
            "rank": [0, 0],
            "node_id": [1, 2],
            "op_class": ["compute", "compute"],
            "src_rank": [0, 0],
            "dst_rank": [0, 0],
            "message_tag": [0, 0],
            "duration_ns": [10.0, 10.0],
            "size_bytes": [0, 0],
        }
    )
    edges = pl.DataFrame({"rank": [0, 0], "src_id": [1, 2], "dst_id": [2, 1]})
    with pytest.warns(RuntimeWarning, match="cycle"):
        dag.solve_distributed_dag(nodes, edges)


@pytest.mark.parametrize("command", ["inspect", "verify-equivalence"])
def test_missing_trace_has_clean_error(
    tmp_path: pathlib.Path, command: str
) -> None:
    missing = str(tmp_path / "absent")
    paths = [missing] if command == "inspect" else [missing, missing]
    result = cli_runner.invoke(cli_app.app, [command, *paths])
    assert result.exit_code == 2, result.exception
    assert "absent" in result.stderr.replace("\n", "")
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("command", ["analyze", "compare"])
def test_invalid_format_is_rejected_before_analysis(
    chakra_pair: ChakraPair,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    from cta import api

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Analysis ran despite an invalid format")

    monkeypatch.setattr(api, command, unexpected)
    baseline, candidate, cache = chakra_pair
    paths = [str(baseline)]
    if command == "compare":
        paths.append(str(candidate))
    result = cli_runner.invoke(
        cli_app.app,
        [command, *paths, "--format", "xml", "--cache-dir", str(cache)],
    )
    assert result.exit_code == 2
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "Unknown --format" in plain


@pytest.mark.parametrize("command", ["analyze", "compare"])
def test_export_import_failure_has_clean_error(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    from cta import models

    def missing_viz(*args: Any, **kwargs: Any) -> None:
        raise ImportError("Install matplotlib to export figures")

    monkeypatch.setattr(models.Report, "export", missing_viz)
    baseline, candidate, cache = chakra_pair
    paths = [str(baseline)]
    if command == "compare":
        paths.append(str(candidate))
    result = cli_runner.invoke(
        cli_app.app,
        [
            command,
            *paths,
            "--format",
            "json",
            "--cache-dir",
            str(cache),
            "--out-dir",
            str(tmp_path),
            "--export",
            "pdf",
        ],
    )
    assert result.exit_code == 2, result.exception
    assert "Install matplotlib" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("override", [False, True])
def test_plot_manifest_cache_selection(
    tmp_path: pathlib.Path, override: bool
) -> None:
    chakra.write_run(tmp_path / "a", world_size=2, compute_us=500)
    chakra.write_run(tmp_path / "b", world_size=2, compute_us=800)
    manifest = tmp_path / "m.yaml"
    manifest.write_text(
        "groups:\n"
        "  - {id: a, path: a}\n"
        "  - {id: b, path: b}\n"
        "config:\n"
        "  cache_dir: manifest-cache\n"
    )
    args = [
        "plot",
        "--manifest",
        str(manifest),
        "--kind",
        "skew",
        "-o",
        str(tmp_path / "figures"),
    ]
    if override:
        args += ["--cache-dir", str(tmp_path / "cli-cache")]
    result = cli_runner.invoke(cli_app.app, args)
    assert result.exit_code == 0, result.output
    expected = "cli-cache" if override else "manifest-cache"
    unexpected = "manifest-cache" if override else "cli-cache"
    assert list((tmp_path / expected).rglob("*.parquet"))
    assert not (tmp_path / unexpected).exists()


def test_plot_runtime_failure_has_clean_error(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cta import api

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Unable to read trace")

    monkeypatch.setattr(api, "analyze", fail)
    baseline, _, cache = chakra_pair
    result = cli_runner.invoke(
        cli_app.app,
        ["plot", str(baseline), "--cache-dir", str(cache), "-o", str(tmp_path)],
    )
    assert result.exit_code == 2, result.exception
    assert "Unable to read trace" in result.stderr


@pytest.fixture(scope="module")
def slower_runs(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Writes runs with steps of 2.4 ms, 8% more and 25% more.

    Args:
        tmp_path_factory: Pytest's factory for module-scoped temp dirs.

    Returns:
        A directory with ``base``, ``slow`` and ``slower`` timing files.
    """
    root = tmp_path_factory.mktemp("slower")
    for name, compute_ms in (("base", 2.0), ("slow", 2.192), ("slower", 2.6)):
        trtexec.write_timing(root / f"{name}.json", compute_ms=compute_ms)
    return root


_COST_ARGS = [
    "--cost-per-gpu-hour=2.5",
    "--gpus=64",
    "--hours-per-month=720",
]


def _compare_slower(root: pathlib.Path, *args: str) -> tuple[int, str, str]:
    """Runs ``cta compare`` on base and slow.

    Returns:
        The exit code, stdout, and stderr on one line without styles.
    """
    result = cli_runner.invoke(
        cli_app.app,
        [
            "compare",
            str(root / "base.json"),
            str(root / "slow.json"),
            f"--cache-dir={root / 'cache'}",
            *args,
        ],
    )
    stderr = re.sub(r"\x1b\[[0-9;]*m", "", result.stderr)
    return result.exit_code, result.stdout, " ".join(stderr.split())


def test_failed_gates_carry_their_cost(slower_runs: pathlib.Path) -> None:
    report = cta.compare(
        *(slower_runs / f"{name}.json" for name in ("base", "slow", "slower")),
        gates={"mean_step_ms": 5.0, "p99_step_ms": 20.0},
        cache_dir=slower_runs / "cache",
        cost=cta.CostInputs(
            cost_per_gpu_hour=2.5, gpus=64, hours_per_month=720
        ),
    )
    costs = [
        (v.metric, v.candidate, v.cost and round(v.cost.monthly_cost))
        for v in report.violations
    ]
    assert costs == [
        ("mean_step_ms", "slow", 9_216),
        ("mean_step_ms", "slower", 28_800),
        ("p99_step_ms", "slower", None),
    ]


_YAML_MANIFEST = """
groups:
  - {{id: base, path: base.json}}
  - {{id: slow, path: slow.json}}
config:
  gates: {{mean_step_ms: 5}}
  cost: {cost}
"""

_TOML_MANIFEST = """
groups = [{id = "base", path = "base.json"}, {id = "slow", path = "slow.json"}]
[config.gates]
mean_step_ms = 5
[config.cost]
cost_per_gpu_hour = 2.5
gpus = 64
hours_per_month = 720
"""


@pytest.mark.parametrize(
    ("suffix", "text"),
    [
        (
            "yaml",
            _YAML_MANIFEST.format(
                cost="{cost_per_gpu_hour: 2.50, gpus: 64, "
                "hours_per_month: '720', currency: null}"
            ),
        ),
        ("toml", _TOML_MANIFEST),
    ],
)
def test_manifest_cost_reaches_the_failed_gate(
    slower_runs: pathlib.Path, suffix: str, text: str
) -> None:
    manifest_path = slower_runs / f"cost.{suffix}"
    manifest_path.write_text(text)
    groups, config = cta.load_manifest(manifest_path)
    (violation,) = cta.run_comparison(groups, config).violations
    assert violation.cost is not None
    assert violation.cost.monthly_cost == pytest.approx(9_216)


def test_options_replace_and_complete_the_manifest_cost(
    slower_runs: pathlib.Path,
) -> None:
    manifest_path = slower_runs / "partial.yaml"
    manifest_path.write_text(
        _YAML_MANIFEST.format(cost="{gpus: 64, hours_per_month: 720}")
    )
    _, config = cta.load_manifest(
        manifest_path,
        cost_options={"cost_per_gpu_hour": 2.5, "gpus": 8, "currency": None},
    )
    assert config.cost == cta.CostInputs(
        cost_per_gpu_hour=2.5, gpus=8, hours_per_month=720
    )

    args = ["compare", f"--manifest={manifest_path}"]
    alone = cli_runner.invoke(cli_app.app, args)
    assert "missing: cost_per_gpu_hour" in " ".join(alone.stderr.split())
    completed = cli_runner.invoke(
        cli_app.app, [*args, "--cost-per-gpu-hour=2.5"]
    )
    assert (completed.exit_code, completed.stderr) == (2, "")
    assert "Gate failed" in completed.stdout


@pytest.mark.parametrize("value", ["2.5", "[]", "false"])
def test_manifest_cost_must_be_a_mapping(
    slower_runs: pathlib.Path, value: str
) -> None:
    manifest_path = slower_runs / "no_mapping.yaml"
    manifest_path.write_text(_YAML_MANIFEST.format(cost=value))
    with pytest.raises(ValueError, match="'cost' must be a mapping"):
        cta.load_manifest(manifest_path)


@pytest.mark.parametrize("cost", ["{gpus: 64}", "{gpus: many}", "2.5"])
def test_plot_ignores_the_cost_of_a_manifest(
    slower_runs: pathlib.Path, tmp_path: pathlib.Path, cost: str
) -> None:
    manifest_path = slower_runs / "plot.yaml"
    manifest_path.write_text(_YAML_MANIFEST.format(cost=cost))
    args = [f"--manifest={manifest_path}", "--kind=breakdown", "--format=svg"]
    result = cli_runner.invoke(
        cli_app.app, ["plot", *args, f"--out-dir={tmp_path}"]
    )
    assert result.exit_code == 0, result.output
    assert list(tmp_path.glob("*.svg"))


def test_incomplete_cost_options_are_an_error(
    slower_runs: pathlib.Path,
) -> None:
    exit_code, stdout, stderr = _compare_slower(
        slower_runs, "--gate=mean_step_ms:5%", "--cost-per-gpu-hour=2.5"
    )
    assert (exit_code, stdout) == (2, "")
    assert "missing: gpus, hours_per_month" in stderr


def test_reports_show_the_cost_of_a_failed_gate(
    slower_runs: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    exit_code, stdout, stderr = _compare_slower(
        slower_runs,
        *_COST_ARGS,
        "--gate=p99_step_ms:5%,mean_step_ms:5%",
        f"--out-dir={tmp_path}",
    )
    assert (exit_code, stderr) == (2, "")
    exported = json.loads((tmp_path / "report.json").read_text())
    mean, p99 = exported["gate_violations"]
    assert mean["cost"]["monthly_cost"] == pytest.approx(9_216)
    assert mean["cost_message"].startswith("Estimated cost: +$9,216/month if")
    assert mean["cost_message"].endswith(
        "; 20 steps, no warm-up skipped, 1 run each)"
    )
    assert p99["cost"] is None
    assert p99["cost_message"].startswith("No cost estimate: it needs a metric")

    printed = " ".join(stdout.split())
    markdown = (tmp_path / "report.md").read_text().replace("\\$", "$")
    for violation in (mean, p99):
        assert violation["cost_message"] in printed
        assert f"\n  - {violation['cost_message']}\n" in markdown


def test_noise_between_runs_fails_the_gate_without_an_amount(
    tmp_path: pathlib.Path,
) -> None:
    for name, compute_ms in {
        "a0": 2.0,
        "a1": 3.0,
        "b0": 2.1,
        "b1": 3.4,
    }.items():
        trtexec.write_timing(tmp_path / f"{name}.json", compute_ms=compute_ms)
    manifest_path = tmp_path / "noise.yaml"
    manifest_path.write_text(
        """
groups:
  - {id: a, trials: [a0.json, a1.json]}
  - {id: b, trials: [b0.json, b1.json]}
config: {gates: {mean_step_ms: 5}}
"""
    )
    result = cli_runner.invoke(
        cli_app.app, ["compare", f"--manifest={manifest_path}", *_COST_ARGS]
    )
    assert (result.exit_code, result.stderr) == (2, "")
    printed = " ".join(result.stdout.split())
    assert "Gate failed on 'mean_step_ms'" in printed
    assert "No cost estimate: the change is not significant (p = 0." in printed
    assert "/month" not in printed


@pytest.mark.filterwarnings("ignore:--warmup-steps:RuntimeWarning")
def test_cost_line_shows_a_warmup_that_was_not_skipped(
    tmp_path: pathlib.Path,
) -> None:
    trtexec.write_timing(tmp_path / "base.json", queries=9)
    trtexec.write_timing(tmp_path / "slow.json", queries=4, compute_ms=3.0)
    exit_code, stdout, _ = _compare_slower(
        tmp_path, *_COST_ARGS, "--gate=mean_step_ms:5%", "--warmup-steps=5"
    )
    assert exit_code == 2
    printed = " ".join(stdout.split())
    assert "; 4 steps, 5 vs 0 warm-up steps skipped, 1 run each)" in printed


def test_cost_line_counts_only_runs_with_the_selected_ranks(
    tmp_path: pathlib.Path,
) -> None:
    for group, scale in (("a", 1.0), ("b", 2.0)):
        for rank in (0, 1):
            path = kineto.write_trace(
                tmp_path / f"{group}{rank}.json",
                attn_us=400.0 * scale,
                gemm_us=600.0 * scale,
            )
            trace = json.loads(path.read_text())
            trace["distributedInfo"] = {"rank": rank, "world_size": 2}
            path.write_text(json.dumps(trace))
    manifest_path = tmp_path / "ranks.yaml"
    manifest_path.write_text(
        """
groups:
  - {id: a, trials: [a0.json, a1.json]}
  - {id: b, trials: [b0.json, b1.json]}
config: {gates: {mean_step_ms: 5}, ranks: [1]}
"""
    )
    with pytest.warns(RuntimeWarning, match="a #0: --ranks asks for 1"):
        result = cli_runner.invoke(
            cli_app.app, ["compare", f"--manifest={manifest_path}", *_COST_ARGS]
        )
    assert result.exit_code == 2, result.output
    assert "skipped, 1 run each)" in " ".join(result.stdout.split())


def test_cost_options_without_a_gate_warn(slower_runs: pathlib.Path) -> None:
    exit_code, _, stderr = _compare_slower(slower_runs, *_COST_ARGS)
    assert exit_code == 0
    assert "no effect without a gate" in stderr


def test_no_costs_are_shown_without_cost_options(
    slower_runs: pathlib.Path,
) -> None:
    exit_code, stdout, stderr = _compare_slower(
        slower_runs, "--gate=mean_step_ms:5%"
    )
    assert (exit_code, stderr) == (2, "")
    assert "cost" not in stdout


@pytest.mark.parametrize("command", ["analyze", "compare"])
def test_existing_file_is_not_an_output_directory(
    chakra_pair: ChakraPair, tmp_path: pathlib.Path, command: str
) -> None:
    baseline, candidate, cache = chakra_pair
    paths = (
        [str(baseline)]
        if command == "analyze"
        else [str(baseline), str(candidate)]
    )
    target = tmp_path / "existing-file"
    target.touch()
    result = cli_runner.invoke(
        cli_app.app,
        [command, *paths, "--cache-dir", str(cache), "-o", str(target)],
    )
    assert result.exit_code == 2, result.exception
    assert "existing-file" in result.stderr.replace("\n", "")
    assert "Traceback" not in result.stderr


def test_analyze_takes_a_quoted_pattern_that_ends_in_a_wildcard_folder(
    tmp_path: pathlib.Path,
) -> None:
    for rank in range(2):
        folder = tmp_path / "run" / f"rank{rank}"
        folder.mkdir(parents=True)
        kineto.write_trace(folder / "trace.json")
    result = cli_runner.invoke(
        cli_app.app,
        ["analyze", str(tmp_path / "run" / "*" / "trace.json")]
        + ["--format", "json", "--cache-dir", str(tmp_path / "cache")],
    )
    assert result.exit_code == 0, result.exception
    assert json.loads(result.stdout)["groups"] == ["run"]


@pytest.mark.parametrize("labels", ["a,delta", "a,a_count"])
def test_label_that_names_a_result_column_is_an_error(
    tmp_path: pathlib.Path, labels: str
) -> None:
    paths = [tmp_path / "x.json", tmp_path / "y.json"]
    for path in paths:
        kineto.write_trace(path)
    result = cli_runner.invoke(
        cli_app.app,
        ["compare", *map(str, paths), "--labels", labels]
        + ["--cache-dir", str(tmp_path / "cache")],
    )
    assert result.exit_code == 2, result.exception
    assert "give the groups other labels" in " ".join(result.stderr.split())


@pytest.mark.parametrize("command", ["compare", "plot"])
@pytest.mark.parametrize(
    ("contents", "key"),
    [
        ("groups: [", "YAML"),
        ("groups:", "groups"),
        ("groups: [null]", "groups[0]"),
        ("groups: []\nconfig: {gates: wrong}", "config.gates"),
        ("groups: []\nconfig: {ranks: [null]}", "config.ranks"),
    ],
)
def test_manifest_cli_reports_invalid_input(
    tmp_path: pathlib.Path, command: str, contents: str, key: str
) -> None:
    path = tmp_path / "malformed.yaml"
    path.write_text(contents)
    result = cli_runner.invoke(cli_app.app, [command, "--manifest", str(path)])
    assert result.exit_code == 2
    assert "error:" in result.output.lower()
    assert key in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "gates",
    [
        ["--gate=mean_step_ms:5", "--gate=total_steps:5"],
        ["--gate=total_steps:5", "-g", "mean_step_ms:5%"],
        ["--gate=total_steps:5,mean_step_ms:5", "--gate=p99_step_ms:90"],
    ],
)
def test_every_gate_option_counts(
    slower_runs: pathlib.Path, gates: list[str]
) -> None:
    code, stdout, _ = _compare_slower(slower_runs, *gates)
    assert code == 2
    assert "Gate failed on 'mean_step_ms'" in stdout
    others = [gate for gate in gates if "mean_step_ms" not in gate]
    code, stdout, _ = _compare_slower(slower_runs, others[0])
    assert (code, "Gate failed" in stdout) == (0, False)


@pytest.mark.parametrize(
    ("second", "message"),
    [
        ("--gate=mean_step_ms:50", "has two thresholds: 5% and 50%"),
        ("--gate=total_steps", "Invalid gate 'total_steps'"),
    ],
)
def test_second_gate_option_is_checked(
    slower_runs: pathlib.Path, second: str, message: str
) -> None:
    code, _, stderr = _compare_slower(
        slower_runs, "--gate=mean_step_ms:5", second
    )
    assert code == 2
    assert message in " ".join(stderr.replace("│", " ").split())


def test_every_gate_option_is_added_to_the_manifest_gates(
    slower_runs: pathlib.Path,
) -> None:
    manifest_path = slower_runs / "gates.yaml"
    manifest_path.write_text(_YAML_MANIFEST.format(cost="null"))
    args = ["compare", f"--manifest={manifest_path}"]
    args += ["--gate=mean_step_ms:90", "--gate=p99_step_ms:5"]
    result = cli_runner.invoke(cli_app.app, args)
    assert result.exit_code == 2
    assert "Gate failed on 'p99_step_ms'" in result.stdout
    assert "Gate failed on 'mean_step_ms'" not in result.stdout
