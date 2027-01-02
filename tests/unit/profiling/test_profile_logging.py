"""Tests of what a profiling run logs about itself."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import inspect
import os
import pathlib
import re
import sys
import types
from typing import Any
import warnings

import polars as pl
import pytest

import cta
from cta import log
from cta import plugins
from cta.profiling import _inproc_runner
from cta.profiling import base
from cta.profiling import recorder as recorder_mod
from cta.profiling import runner
from cta.profiling.profilers import jax as jax_prof
from cta.profiling.profilers import jtop as jtop_prof
from cta.profiling.profilers import kineto as kineto_prof
from cta.profiling.profilers import nsys as nsys_prof
from cta.profiling.profilers import perf as perf_prof
from cta.profiling.profilers import tensorrt as trt_prof
from tests._fixtures import jax as jax_fixture
from tests._fixtures import logs
from tests._fixtures import trtexec as trtexec_fixture

_PASS = [sys.executable, "-c", "pass"]


class _Recorded:
    """A profiler that returns what it added to the recorder."""

    name = "recorded"
    version = "1.0"
    modes: tuple[str, ...] = ("subprocess", "inprocess", "sidecar")
    description = ""
    stop_error: type[BaseException] | None = None

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        return list(command)

    def start(self, ctx: base.ProfilerContext) -> None:
        (ctx.raw_dir / "raw.bin").write_bytes(b"x" * 2_000_000)

    def stop(self, state: None, ctx: base.ProfilerContext) -> None:
        if self.stop_error is not None:
            raise self.stop_error("canary")

    def convert(
        self, ctx: base.ProfilerContext, state: None = None
    ) -> dict[str, base.TableOutput]:
        ctx.recorder.add_cpu_function("f", 1_000, calls=1)
        return dict(ctx.recorder.to_tables())


class _FailsToStop(_Recorded):
    name = "fails"
    stop_error: type[BaseException] | None = OSError


def _ctx(tmp_path: pathlib.Path, **options: Any) -> base.ProfilerContext:
    folders = tmp_path / "raw", tmp_path / "tables"
    for folder in folders:
        folder.mkdir()
    return base.ProfilerContext(
        raw_dir=folders[0],
        tables_dir=folders[1],
        options=options,
        profiler_args=(),
        recorder=recorder_mod.TraceRecorder(),
    )


def test_a_command_run_is_logged_from_setup_to_bundle(
    tmp_path: pathlib.Path,
) -> None:
    with logs.recorded() as records:
        cta.profile_command(
            "cprofile",
            [*_PASS, "--token", "canary"],
            out_dir=tmp_path / "out",
            options={"builtins": False},
            keep_raw=True,
        )
    setup = records.data("profile.setup")
    assert setup == {
        "mode": "subprocess",
        "sidecar": None,
        "program": pathlib.Path(sys.executable).name,
        "arguments": 4,
        "profiler_args": 0,
        "out_dir_name": "out",
    }
    assert records.data("profile.options")["profiler_options"] == {
        "builtins": False
    }
    assert records.data("profile.folders")["out_dir"].endswith("/out")
    assert records.data("profile.command")["exit_code"] == 0
    assert records.data("profile.captures")["files"] == 1
    assert (
        records.data("profile.capture_files")["file_bytes"]["profile.pstats"]
        > 0
    )
    assert records.data("profile.convert")["dur_ms"] > 0
    done = records.data("bundle.done")
    assert done["table_rows"]["cpu_functions"] > 0
    assert (done["raw_files"], done["old_files_removed"]) == (1, 0)
    assert "canary" not in str(records)
    events = [record["event"] for record in records]
    assert events.index("profile.setup") < events.index("profile.command")
    assert events.index("profile.convert") < events.index("bundle.done")


def test_a_replaced_bundle_is_logged(tmp_path: pathlib.Path) -> None:
    def run() -> logs.Records:
        with logs.recorded() as records:
            cta.profile_command(
                "cprofile",
                _PASS,
                out_dir=tmp_path,
                keep_raw=True,
                overwrite=True,
            )
        return records

    first = run()
    assert not first.of("bundle.old_unreadable")
    assert first.data("bundle.done")["old_files_removed"] == 0
    assert run().data("bundle.done")["old_files_removed"] == 1
    (tmp_path / "cta_profile.json").write_text("{")
    third = run()
    assert third.data("bundle.old_unreadable")["error"] == "JSONDecodeError"
    assert third.data("bundle.done")["old_files_removed"] == 0


@pytest.mark.parametrize(
    ("command", "name"),
    [
        (["python", "x.py"], "python"),
        (["/a b/python"], None),
        (["./run.sh"], "run.sh"),
        (["--onnx=secret"], None),
        (["-h"], None),
        (["python x.py --data /secret"], None),
        (["TOKEN=secret"], None),
    ],
)
def test_program_name_is_never_an_argument(
    command: list[str], name: str | None
) -> None:
    assert runner._program_name(command) == name


@pytest.mark.parametrize("keep_raw", [False, True])
def test_a_failed_command_is_logged(
    keep_raw: bool, tmp_path: pathlib.Path
) -> None:
    with (
        logs.recorded() as records,
        pytest.raises(cta.ProfileCommandError),
    ):
        cta.profile_command(
            "cprofile",
            [sys.executable, "-c", "raise SystemExit(4)"],
            out_dir=tmp_path / "out",
            keep_raw=keep_raw,
        )
    assert records.data("profile.command")["exit_code"] == 4
    assert records.data("bundle.discarded") == {
        "raw_files_kept": int(keep_raw),
        "folder_existed": False,
    }
    assert not records.of("bundle.done")


def test_a_program_that_does_not_exist_is_logged(
    tmp_path: pathlib.Path,
) -> None:
    with logs.recorded() as records, pytest.raises(FileNotFoundError):
        cta.profile_command(
            _FailsToStop(),
            ["/nowhere/app"],
            out_dir=tmp_path / "out",
            sidecar=_FailsToStop(),
        )
    assert records.data("profile.command")["error"] == "FileNotFoundError"
    (dropped,) = records.of("profile.error_dropped")
    assert dropped["msg"].startswith("fails ")
    assert dropped["data"]["error"] == "OSError"


def test_a_sidecar_that_runs_alone_gets_its_state_back(
    tmp_path: pathlib.Path,
) -> None:
    seen: list[object] = []

    class _Alone(_Recorded):
        modes = ("sidecar",)

        def start(self, ctx: base.ProfilerContext) -> Any:
            return "state"

        def convert(
            self, ctx: base.ProfilerContext, state: Any = None
        ) -> dict[str, base.TableOutput]:
            seen.append(state)
            return super().convert(ctx)

    with logs.recorded() as records:
        cta.profile_command(_Alone(), _PASS, out_dir=tmp_path / "out")
    assert seen == ["state"]
    assert records.data("profile.setup")["mode"] == "sidecar"


def test_a_session_logs_its_steps(tmp_path: pathlib.Path) -> None:
    with (
        logs.recorded() as records,
        cta.profile("cprofile", out_dir=tmp_path / "out") as prof,
    ):
        for step in (5, 5, 9):
            with prof.step(step):
                pass
    assert records.data("profile.setup")["mode"] == "inprocess"
    assert records.data("profile.setup")["program"] is None
    assert records.data("profile.steps") == {"steps": 3, "timed_by": "cta"}
    assert records.data("profile.captures")["files"] == 1
    assert records.data("bundle.done")["table_rows"]["steps"] == 3


@pytest.mark.parametrize("is_logged", [False, True])
def test_a_cprofile_session_does_not_measure_the_logging(
    is_logged: bool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with (
        logs.recorded() if is_logged else contextlib.nullcontext(),
        cta.profile("cprofile", out_dir=tmp_path / "out"),
    ):
        sum(range(3))
    table = pl.read_parquet(
        tmp_path / "out" / "tables" / "cpu_functions.parquet"
    )
    files = ("base.py", "contextlib.py", "log.py", "os.py", "runner.py")
    measured = [
        name.split(":")[-1] for name in table["name"] if name.startswith(files)
    ]
    assert measured == ["__exit__"]


class _Interrupted(BaseException):
    pass


@pytest.mark.parametrize("error", [OSError, _Interrupted])
@pytest.mark.parametrize("block_fails", [False, True])
def test_a_session_that_fails_to_stop_discards_once(
    block_fails: bool,
    error: type[BaseException],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_FailsToStop, "stop_error", error)
    out_dir = tmp_path / "out"
    (out_dir / "raw").mkdir(parents=True)
    (out_dir / "raw" / "mine").touch()
    with (
        logs.recorded() as records,
        pytest.raises(ValueError if block_fails else error),
        cta.profile(
            _FailsToStop(),
            out_dir=out_dir,
            sidecar=_FailsToStop(),
            keep_raw=True,
            overwrite=True,
        ),
    ):
        if block_fails:
            raise ValueError
    assert records.data("bundle.discarded")["folder_existed"] is True
    assert len(list(out_dir.glob("raw/failed_*"))) == 1
    dropped = records.of("profile.error_dropped")
    assert len(dropped) == (2 if block_fails else 1)
    assert "canary" not in str(records)


def test_sidecar_error_after_a_failed_start_has_the_rank(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: _Recorded, ctx: base.ProfilerContext) -> None:
        raise KeyError

    primary = _Recorded()
    monkeypatch.setattr(primary, "start", types.MethodType(fail, primary))
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with (
        logs.recorded() as records,
        pytest.raises(KeyError),
        cta.profile(primary, out_dir=tmp_path / "out", sidecar=_FailsToStop()),
    ):
        pass
    assert records.data("profile.error_dropped")["rank"] == 1


def test_captures_are_measured_in_megabytes(tmp_path: pathlib.Path) -> None:
    with (
        logs.recorded() as records,
        cta.profile(_Recorded(), out_dir=tmp_path / "out"),
    ):
        pass
    assert records.data("profile.captures") == {"files": 1, "megabytes": 2.0}


def test_only_tables_that_differ_are_called_dropped(
    tmp_path: pathlib.Path,
) -> None:
    def run(frame: pl.DataFrame | None) -> logs.Records:
        with (
            logs.recorded() as records,
            cta.profile(
                _Recorded(), out_dir=tmp_path / str(frame is None)
            ) as prof,
        ):
            if frame is not None:
                prof.recorder.add_table("cpu_functions", frame)
        return records

    assert not run(None).of("profile.tables_dropped")
    tables = {"steps": pl.DataFrame({"a": [1]})}
    other = {"steps": pl.DataFrame({"a": [2]}), "x": pl.DataFrame({"a": [1]})}
    with logs.recorded() as records:
        merged = runner._merge_tables(tables, other, other)
    assert merged["steps"] is tables["steps"]
    assert merged["x"] is other["x"]
    dropped = records.of("profile.tables_dropped")
    assert [r["data"]["tables"] for r in dropped] == [["steps"], ["steps"]]
    assert "recorder" in dropped[0]["msg"]
    assert "sidecar" in dropped[1]["msg"]


@pytest.mark.parametrize(
    "name",
    [
        "chakra",
        "cprofile",
        "jax",
        "jtop",
        "kineto",
        "ncu",
        "nsys",
        "perf",
        "tensorrt",
    ],
)
def test_profilers_list_the_options_they_read(name: str) -> None:
    profiler: Any = plugins.PROFILERS[name]
    source = inspect.getsource(sys.modules[type(profiler).__module__])
    read = set(re.findall(r'options\.get\(\s*"(\w+)"', source))
    if "find_tool(" in source:
        read.add("executable")
    documented = re.findall(
        r"^        (\w+): ", inspect.getdoc(type(profiler)) or "", re.M
    ) or re.findall(r"^    (\w+): ", inspect.getdoc(type(profiler)) or "", re.M)
    assert set(profiler.option_names) == read == set(documented)
    assert len(set(profiler.option_names)) == len(profiler.option_names)


@pytest.mark.parametrize("as_session", [False, True])
def test_unknown_options_give_one_warning_each(
    as_session: bool, tmp_path: pathlib.Path
) -> None:
    options: dict[str, Any] = {
        "out_dir": tmp_path / "out",
        "options": {"bultins": True, "set": 1, "builtins": True},
        "sidecar": "jtop",
        "sidecar_options": {"sampler": lambda: {"GPU": 1.0}, "intervall": 1},
    }
    with pytest.warns(log.CtaWarning) as caught:
        if as_session:
            with cta.profile("cprofile", **options):
                pass
        else:
            cta.profile_command("cprofile", _PASS, **options)
    assert sorted(str(w.message) for w in caught) == [
        "cprofile has no option 'bultins' or 'set', so it is ignored (its "
        "options: builtins)",
        "jtop has no option 'intervall', so it is ignored (its options: "
        "interval_s, sampler)",
    ]
    assert {w.filename for w in caught} == {__file__}


def test_options_are_only_checked_if_the_class_lists_them() -> None:
    class _Plugin:
        name = "plugin"

    class _ReadsMore(nsys_prof.NsysProfiler):
        pass

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for profiler in (_Plugin(), _ReadsMore()):
            base.warn_about_unknown_options(profiler, {"x": 1})  # type: ignore[arg-type]
        base.warn_about_unknown_options(plugins.PROFILERS["chakra"], {})
    with pytest.warns(log.CtaWarning, match=r"'x', so it is ignored \(it has"):
        base.warn_about_unknown_options(plugins.PROFILERS["chakra"], {"x": 1})


def test_tool_is_looked_up_in_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = tmp_path / "tool"
    tool.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("TOOL_B", "/from/b")

    def find(**options: str) -> str:
        return base.find_tool("p", "tool", options, "TOOL_A", "TOOL_B")

    with logs.recorded() as records:
        assert find(executable="/from/option") == "/from/option"
        assert find() == str(tool)
        monkeypatch.setenv("PATH", "")
        assert find() == "/from/b"
        monkeypatch.setenv("TOOL_A", "/from/a")
        assert find() == "/from/a"
    found = [record["msg"] for record in records.of("profile.tool")]
    assert [msg.rpartition(" ")[2] for msg in found] == [
        "option",
        "PATH",
        "TOOL_B",
        "TOOL_A",
    ]
    monkeypatch.delenv("TOOL_A")
    monkeypatch.delenv("TOOL_B")
    with pytest.raises(RuntimeError) as info:
        find()
    assert str(info.value) == (
        "Cannot run 'p' profiler: 'tool' executable not found on PATH (set "
        "TOOL_A or pass --opt executable=/path/to/tool)."
    )


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, []),
        ({"RANK": "2", "WORLD_SIZE": "4"}, ["rank 2 of 4, from RANK"]),
        (
            {"RANK": "9", "SLURM_PROCID": "1", "SLURM_NTASKS": "2"},
            ["rank 1 of 2, from SLURM_PROCID"],
        ),
        ({"RANK": "canary"}, ["profile.rank_unknown"]),
        ({"PMI_RANK": "3", "PMI_SIZE": "3"}, ["profile.rank_unknown"]),
    ],
)
def test_rank_of_the_launcher_is_logged(
    env: dict[str, str], expected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [n for pair in base._LAUNCHER_ENV for n in pair]:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with logs.recorded() as records:
        base.log_launcher_rank()
    found = [
        r["msg"] if r["event"] == "profile.rank" else r["event"]
        for r in records
    ]
    assert found == expected
    assert "canary" not in str(records)


def test_perf_logs_what_it_could_not_read() -> None:
    text = (
        "app 1 1.0:  10 cycles: \n"
        "\t1 [unknown] ([unknown])\n"
        "\t2 main+0x1 (/bin/app)\n"
        "\n"
        "app 1 1.1:  10 task-clock: \n"
        "\t2 main+0x1 (/bin/app)\n"
        "\tnot a frame\n"
        "neither a header\n"
    )
    with logs.recorded() as records:
        perf_prof.parse_perf_script(text, freq_hz=50.0)
        perf_prof.parse_perf_script("")
    first, empty = (record["data"] for record in records.of("perf.parsed"))
    assert first == {
        "samples": 2,
        "functions": 2,
        "samples_without_symbol": 1,
        "lines_skipped": 2,
        "events": ["cycles", "task-clock"],
        "freq_hz": 50.0,
    }
    assert empty["samples"] == 0


def test_perf_script_is_timed(tmp_path: pathlib.Path) -> None:
    tool = tmp_path / "perf"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    ctx = _ctx(tmp_path, executable=str(tool))
    (ctx.raw_dir / "perf.data").touch()
    with logs.recorded() as records:
        perf_prof.PerfProfiler().convert(ctx)
    assert records.data("perf.script")["dur_ms"] > 0


def test_trtexec_flags_are_logged_without_values(
    tmp_path: pathlib.Path,
) -> None:
    ctx = _ctx(tmp_path, separate_profile_run=False)
    ctx.profiler_args = ("--exportLayerInfo", "/canary/l.json")
    command = ["trtexec", "--onnx=canary", "--exportTimes=/canary/t.json"]
    with logs.recorded() as records:
        trt_prof.TensorRTProfiler().build_command(command, ctx)
    assert records.data("trtexec.flags") == {
        "added": ["--exportProfile", "--profilingVerbosity"],
        "already_there": ["--exportTimes", "--exportLayerInfo"],
    }
    assert "canary" not in str(records)


@pytest.mark.parametrize(
    ("script", "finding"),
    [
        ("echo '  --separateProfileRun [deprecated]'", "deprecated"),
        ("echo '  --separateProfileRun  Run'", "needed"),
        ("echo '  --exportProfile'", "gone"),
        ("echo usage", "unknown, as this is not its help"),
        ("exit 1", "unknown, as the help failed with CalledProcessError"),
    ],
)
def test_trtexec_help_is_logged(
    script: str, finding: str, tmp_path: pathlib.Path
) -> None:
    tool = tmp_path / "trtexec"
    tool.write_text(f"#!/bin/sh\n{script}\n")
    tool.chmod(0o755)
    with logs.recorded() as records:
        trt_prof._needs_separate_profile_run(str(tool), _ctx(tmp_path))
    (record,) = records.of("trtexec.help")
    assert record["msg"].endswith(f": {finding}")


def test_trtexec_exports_are_counted(tmp_path: pathlib.Path) -> None:
    ctx = _ctx(tmp_path)
    trtexec_fixture.write_timing(ctx.raw_dir / "times.json")
    (ctx.raw_dir / "other.json").write_text("{}")
    with logs.recorded() as records:
        trt_prof.TensorRTProfiler().convert(ctx)
    assert records.data("trtexec.exports") == {
        "files": 2,
        "read_as": {
            "trtexec_timing": 1,
            "trtexec_profile": 0,
            "trtexec_engine": 0,
        },
    }
    ingest = records.data("profile.ingest")
    assert (ingest["format"], ingest["files"]) == ("trtexec_timing", 1)


def test_jtop_logs_its_samples(tmp_path: pathlib.Path) -> None:
    def fails() -> dict[str, Any]:
        raise OSError("canary")

    profiler = jtop_prof.JtopProfiler()
    ctx = _ctx(tmp_path, sampler=fails)
    with logs.recorded() as records:
        state = profiler.start(ctx)
        state.thread.join()
        with pytest.raises(OSError, match="canary"):
            profiler.stop(state, ctx)
    assert records.data("jtop.samples") == {
        "samples": 0,
        "error": "OSError",
        "still_running": False,
    }


def test_jax_logs_the_files_it_cannot_read(tmp_path: pathlib.Path) -> None:
    ctx = _ctx(tmp_path)
    jax_fixture.write_trace(ctx.raw_dir / "h.trace.json.gz")
    (ctx.raw_dir / "other.txt").touch()
    with logs.recorded() as records:
        jax_prof.JaxProfiler().convert(ctx)
    assert records.data("jax.captures") == {"files": 2, "read": 1}


@pytest.mark.parametrize(
    ("options", "activities", "chosen_by"),
    [({}, "CPU, CUDA", "default"), ({"activities": "cpu"}, "CPU", "option")],
)
def test_kineto_logs_its_activities_and_windows(
    options: dict[str, Any],
    activities: str,
    chosen_by: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Profile:
        def __init__(self, on_trace_ready: Any, **options: Any) -> None:
            self.on_trace_ready = on_trace_ready

        def __enter__(self) -> None:
            pass

        def __exit__(self, *args: object) -> None:
            self.on_trace_ready(self)

        def export_chrome_trace(self, path: str) -> None:
            pathlib.Path(path).write_text("{}")

    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True)
    )
    torch_profiler = types.SimpleNamespace(
        ProfilerActivity=types.SimpleNamespace(
            CPU=types.SimpleNamespace(name="CPU"),
            CUDA=types.SimpleNamespace(name="CUDA"),
        ),
        profile=_Profile,
        schedule=lambda **options: None,
    )
    monkeypatch.setattr(
        kineto_prof, "_import_torch", lambda: (torch, torch_profiler)
    )
    profiler = kineto_prof.KinetoProfiler()
    ctx = _ctx(tmp_path, active=1, **options)
    with logs.recorded() as records:
        state = profiler.start(ctx)
        profiler.stop(state, ctx)
    (record,) = records.of("kineto.activities")
    assert record["msg"] == f"PyTorch records {activities}"
    assert record["data"] == {"chosen_by": chosen_by}
    assert records.data("kineto.windows") == {"windows": 1}


def test_recorder_logs_energy_it_has_to_add_up() -> None:
    recorder = recorder_mod.TraceRecorder()
    for second in (0.0, 1.0):
        recorder.add_sample(second, device=3, power_total_w=2.0)
        recorder.add_sample(second, device=1, cumulative_energy_j=second)
    with logs.recorded() as records:
        recorder.to_tables()
    assert records.data("recorder.energy_integrated") == {"devices": [3]}


def test_a_bare_script_is_logged_as_run_by_this_python() -> None:
    with logs.recorded() as records:
        _inproc_runner.split_python_target(["python", "x.py"])
        assert _inproc_runner.split_python_target(["x.py"])[0]
    assert len(records.of("profile.own_python")) == 1


@pytest.mark.parametrize("has_rank_0", [True, False])
def test_moved_ranks_are_logged(
    has_rank_0: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(os.environ, "RANK", "1")
    monkeypatch.setitem(os.environ, "WORLD_SIZE", "2")
    frame = pl.DataFrame({"rank": [0, 1] if has_rank_0 else [1]})
    with logs.recorded() as records:
        base.tag_rank({"steps": frame, "x": pl.DataFrame({"a": [1]})})
        base.tag_rank({})
    (record,) = records.of("profile.ranks_moved")
    assert record["msg"].endswith(" 2" if has_rank_0 else " 0")
    assert record["data"]["tables"] == ["steps", "x"]
