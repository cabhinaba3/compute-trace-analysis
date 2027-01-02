"""Tests of what the process that runs a profiled program logs."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from typing import Any

import pytest

import cta
from cta import log
from tests._fixtures import kineto
from tests._fixtures import logs

_TORCH_PROFILER = """
import enum, os, shutil
class ProfilerActivity(enum.Enum):
    CPU = 0
    CUDA = 1
def schedule(**kwargs): pass
class profile:
    def __init__(self, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args):
        if "STOP_FAILS" in os.environ: raise RuntimeError("canary")
    def export_chrome_trace(self, path):
        shutil.copy(os.path.join(os.path.dirname(__file__), "t.json"), path)
"""


@pytest.fixture
def env(tmp_path: pathlib.Path) -> dict[str, str]:
    """Puts a ``torch`` on the path whose profiler writes a small trace."""
    torch = tmp_path / "lib" / "torch"
    torch.mkdir(parents=True)
    (torch / "__init__.py").write_text("")
    (torch / "profiler.py").write_text(_TORCH_PROFILER)
    kineto.write_trace(torch / "t.json")
    paths = [str(torch.parent), os.environ.get("PYTHONPATH", "")]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))}


def _profile(
    folder: pathlib.Path,
    code: str,
    *options: str,
    env: dict[str, str],
    arguments: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    script = folder / "train.py"
    script.write_text(code)
    return subprocess.run(
        [sys.executable, "-m", "cta", "profile", "kineto", *options]
        + ["-o", str(folder / "out"), "--", sys.executable, str(script)]
        + list(arguments),
        env=env,
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _wrote_a_bundle(folder: pathlib.Path) -> bool:
    return (folder / "out" / "cta_profile.json").is_file()


def test_the_program_process_logs_like_cta_itself(
    tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    result = _profile(
        tmp_path, "print('hi')", "-v", "--log-file", "run.jsonl", env=env
    )
    assert result.returncode == 0, result.stderr
    records = logs.read(tmp_path / "run.jsonl")
    (begin,), (end,) = records.of("inproc.begin"), records.of("inproc.end")
    (setup,) = records.of("profile.setup")
    assert begin["run"] == end["run"] == setup["run"]
    assert begin["pid"] == end["pid"] != setup["pid"]
    assert begin["logger"] == end["logger"] == "cta.profiling._inproc_runner"
    assert records.data("kineto.activities")["chosen_by"] == "default"
    assert end["data"]["exit_code"] == 0
    assert end["data"]["program_error"] is None
    assert end["data"]["stop_ms"] > 0
    lines = result.stderr.splitlines()
    for text in ("starting kineto in", "PyTorch records CPU", "program ended"):
        assert sum(text in line for line in lines) == 1, text
    assert not any("DEBUG" in line for line in lines)


def test_levels_per_module_reach_the_program_process(
    tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    level = "off,profiling._inproc_runner=info"
    result = _profile(tmp_path, "pass", "--log-level", level, env=env)
    lines = result.stderr.splitlines()
    assert ["starting" in lines[0], "ended" in lines[1]] == [True, True]
    assert len(lines) == 2


def test_log_settings_survive_another_folder_and_environment(
    tmp_path: pathlib.Path,
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    with log.configure("off", file="run.jsonl"):
        cta.profile_command(
            "kineto",
            [sys.executable, "-c", "pass"],
            out_dir=tmp_path / "out",
            cwd=tmp_path / "elsewhere",
            env={"PYTHONPATH": env["PYTHONPATH"]},
        )
    records = logs.read(tmp_path / "run.jsonl")
    assert len(records.of("inproc.end")) == 1
    assert records.data("profile.folders")["env_replaced"] is True
    assert not list((tmp_path / "elsewhere").iterdir())


@pytest.mark.parametrize("options", [(), ("--log-file", "run.jsonl")])
def test_logging_of_the_program_is_left_alone(
    options: tuple[str, ...], tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    code = (
        "import atexit, logging, sys\n"
        "logging.basicConfig(level=logging.DEBUG, stream=sys.stderr)\n"
        "root, cta = logging.getLogger(), logging.getLogger('cta')\n"
        "print(cta.level, cta.propagate, len(cta.handlers), cta.disabled)\n"
        "logging.info('mine')\n"
        "logging.disable(logging.INFO)\n"
        "atexit.register(lambda: print(logging.root.manager.disable))\n"
    )
    result = _profile(tmp_path, code, *options, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stderr == "INFO:root:mine\n"
    assert result.stdout.startswith("0 True 1 False\n20\n")


@pytest.mark.parametrize(
    "code",
    [
        "import logging; logging.disable(logging.CRITICAL)",
        "import logging.config as c; c.dictConfig({'version': 1})",
        "import logging; logging.shutdown()",
        "import logging; logging.setLogRecordFactory(lambda *a, **k: 1 / 0)",
        "import sys; sys.stderr.close()",
        "import sys; sys.stderr = sys.stdout = open('mine.txt', 'w')",
        "import sys; del sys.stderr",
        "import os; os.closerange(3, 256); open('mine.txt', 'w').write('x')",
        "from cta import log; log.configure('debug', file='mine.txt')",
        "import os; os.chdir('/')",
        "import sys; sys.exit()",
        "import logging\n"
        "for n in logging.root.manager.loggerDict:\n"
        "    logging.getLogger(n).setLevel(logging.ERROR)",
        "import logging\n"
        "class H(logging.Handler):\n"
        "    def emit(self, record): raise RuntimeError\n"
        "logging.getLogger('cta').addHandler(H())",
    ],
)
def test_the_end_is_logged_whatever_the_program_did(
    code: str, tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    result = _profile(tmp_path, code, "-vv", "--log-file", "run.jsonl", env=env)
    assert result.returncode == 0, result.stderr
    assert _wrote_a_bundle(tmp_path)
    end = logs.read(tmp_path / "run.jsonl").data("inproc.end")
    assert end["exit_code"] == 0
    assert result.stderr.count("the program ended") == 1
    mine = tmp_path / "mine.txt"
    assert not mine.exists() or mine.read_text() in ("", "x")


_OPEN_A_FILE = "global f; f = open('mine.txt', 'w', 1); f.write('mine\\n')"


@pytest.mark.parametrize(
    ("closes", "code"),
    [
        ("", _OPEN_A_FILE),
        ("", f"import os; os.close(2); {_OPEN_A_FILE}"),
        (" 2>&-", _OPEN_A_FILE),
    ],
)
@pytest.mark.parametrize(
    "options", [("-v",), ("-v", "--log-file", "run.jsonl")]
)
def test_log_lines_go_to_no_file_but_the_log(
    closes: str,
    code: str,
    options: tuple[str, ...],
    tmp_path: pathlib.Path,
    env: dict[str, str],
) -> None:
    (tmp_path / "train.py").write_text(f"def main():\n    {code}\nmain()\n")
    command = [sys.executable, "-m", "cta", "profile", "kineto", *options]
    command += ["-o", "out", "--", sys.executable, "train.py"]
    completed = subprocess.run(
        ["/bin/sh", "-c", f'exec "$@"{closes}', "sh", *command],
        env=env,
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        timeout=120,
    )
    assert completed.returncode == 0
    assert (tmp_path / "mine.txt").read_text() == "mine\n"
    if "--log-file" in options:
        assert logs.read(tmp_path / "run.jsonl").of("inproc.end")


@pytest.mark.parametrize("closes", ["2>&-", ">&-", ">&- 2>&-"])
def test_output_of_native_code_stays_out_of_the_log(
    closes: str, tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    (tmp_path / "lib" / "torch" / "__init__.py").write_text(
        "import contextlib, os\n"
        "for fd in (1, 2):\n"
        "    with contextlib.suppress(OSError): os.write(fd, b'native\\n')\n"
    )
    (tmp_path / "train.py").touch()
    command = [sys.executable, "-m", "cta", "profile", "kineto", "-o", "out"]
    command += ["--log-file", "run.jsonl", "--", sys.executable, "train.py"]
    completed = subprocess.run(
        ["/bin/sh", "-c", f'exec "$@" {closes}', "sh", *command],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
    )
    assert completed.returncode == 0
    assert "native" not in (tmp_path / "run.jsonl").read_text().splitlines()
    assert logs.read(tmp_path / "run.jsonl").of("inproc.end")


_SETS_UP_LOGGING = """
import logging, signal
class Record(logging.LogRecord): pass
logging.setLogRecordFactory(Record)
logging.disable(5)
logging.getLogger("cta").setLevel(41)
signal.signal(signal.SIGPIPE, signal.SIG_DFL)
"""


@pytest.mark.parametrize("options", [(), ("--log-file", "run.jsonl")])
def test_program_finds_logging_as_the_framework_set_it_up(
    options: tuple[str, ...], tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    (tmp_path / "lib" / "torch" / "__init__.py").write_text(_SETS_UP_LOGGING)
    code = (
        "import logging, signal\n"
        "print(logging.getLogRecordFactory().__name__)\n"
        "print(logging.root.manager.disable)\n"
        "print(logging.getLogger('cta').level)\n"
        "print(signal.getsignal(signal.SIGPIPE).name)\n"
    )
    result = _profile(tmp_path, code, *options, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("Record\n5\n41\nSIG_DFL\n")


@pytest.mark.parametrize("sigpipe", ["SIG_DFL", "SIG_IGN"])
def test_a_reader_that_has_gone_does_not_cost_the_capture(
    sigpipe: str, tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    script = tmp_path / "train.py"
    script.write_text(
        "import pathlib, signal, time\n"
        f"signal.signal(signal.SIGPIPE, signal.{sigpipe})\n"
        "while not pathlib.Path('gone').exists(): time.sleep(0.01)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "cta", "profile", "kineto", "-vv"]
        + ["-o", "out", "--log-file", "run.jsonl"]
        + ["--", sys.executable, str(script)],
        env=env,
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stderr is not None
    assert any(b"PyTorch records" in line for line in process.stderr)
    process.stderr.close()
    (tmp_path / "gone").touch()
    assert process.wait(timeout=60) == 0
    assert _wrote_a_bundle(tmp_path)
    assert len(logs.read(tmp_path / "run.jsonl").of("inproc.end")) == 1


@pytest.mark.parametrize(
    "settings",
    [
        None,
        5,
        [],
        {},
        {"levels": {"cta.ingest": 10}, "file": None, "run": "r"},
        {"levels": {"cta": "x"}, "file": None, "run": "r"},
        {"levels": {"cta": 10}, "file": 5, "run": "r"},
        {"levels": {"cta": 50}, "file": "/nowhere/run.jsonl", "run": "r"},
    ],
)
def test_bad_log_settings_do_not_stop_the_program(
    settings: Any, tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    payload = {
        "profiler": "kineto",
        "raw_dir": str(tmp_path),
        "tables_dir": str(tmp_path),
        "log": settings,
    }
    result = subprocess.run(
        [sys.executable, "-m", "cta.profiling._inproc_runner"]
        + [json.dumps(payload), "--", "-c", "print('hi')"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (result.returncode, result.stdout) == (0, "hi\n")
    assert list(tmp_path.glob("*.json.gz"))
    lines = result.stderr.splitlines()
    assert all("the log file is not used" in line for line in lines)
    assert bool(lines) == ("nowhere" in str(settings))


@pytest.mark.parametrize("stop_fails", [False, True])
@pytest.mark.parametrize(
    ("code", "exit_code", "error"),
    [
        ("raise ValueError('canary')", None, "ValueError"),
        ("import sys; sys.exit('canary')", 1, None),
        ("import sys; sys.exit(3)", 3, None),
    ],
)
def test_errors_of_the_program_are_shown_as_without_a_log(
    code: str,
    exit_code: int | None,
    error: str | None,
    stop_fails: bool,
    tmp_path: pathlib.Path,
    env: dict[str, str],
) -> None:
    if stop_fails:
        env = {**env, "STOP_FAILS": "1"}
    plain = _profile(tmp_path, code, env=env)
    logged = _profile(tmp_path, code, "--log-file", "run.jsonl", env=env)
    assert plain.returncode == logged.returncode != 0
    assert plain.stderr == logged.stderr
    end = logs.read(tmp_path / "run.jsonl").data("inproc.end")
    assert (end["exit_code"], end["program_error"]) == (exit_code, error)
    assert end["stop_error"] == ("RuntimeError" if stop_fails else None)
    assert "canary" not in (tmp_path / "run.jsonl").read_text()


@pytest.mark.parametrize("options", [(), ("--log-file", "run.jsonl")])
def test_a_profiler_that_fails_to_stop_fails_the_run(
    options: tuple[str, ...], tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    env = {**env, "STOP_FAILS": "1"}
    result = _profile(tmp_path, "pass", *options, env=env)
    assert result.returncode == 1
    assert "RuntimeError: canary" in result.stderr
    assert not (tmp_path / "out").exists()


def test_the_program_process_does_not_log_arguments(
    tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    result = _profile(
        tmp_path,
        "print(__import__('sys').argv)",
        *("-vv", "--log-file", "run.jsonl"),
        env={**env, "SECRET": "canary"},
        arguments=("--token", "canary"),
    )
    assert "canary" in result.stdout
    assert "canary" not in result.stderr
    assert "canary" not in (tmp_path / "run.jsonl").read_text()


def test_session_under_a_launcher_logs_the_rank(
    tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    code = (
        "import cta\n"
        "from cta import log\n"
        "options = {'wait': 0, 'active': 1}\n"
        "with log.configure('off', file='run.jsonl'):\n"
        "    with cta.profile('kineto', out_dir='out', options=options): pass\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        env={**env, "RANK": "1", "WORLD_SIZE": "2"},
        cwd=tmp_path,
        timeout=120,
        check=True,
    )
    records = logs.read(tmp_path / "run.jsonl")
    profiling = [r for r in records if r["logger"].startswith("cta.profiling")]
    assert {"kineto.activities", "kineto.windows", "bundle.done"} <= {
        record["event"] for record in profiling
    }
    assert {record["data"].get("rank") for record in profiling} == {1}


def test_ranks_of_a_launcher_can_be_told_apart(
    tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    env = {**env, "RANK": "1", "WORLD_SIZE": "2"}
    _profile(tmp_path, "pass", "--log-file", "run.jsonl", env=env)
    records = logs.read(tmp_path / "run.jsonl")
    profiling = [r for r in records if r["logger"].startswith("cta.profiling")]
    assert len(profiling) > 10
    assert all(r["data"]["rank"] == 1 for r in profiling)
    assert records.data("profile.ranks_moved")["rank"] == 1
    (rank,) = records.of("profile.rank")
    assert rank["msg"] == "rank 1 of 2, from RANK"


def test_a_profiler_that_cannot_start_is_in_the_log(
    tmp_path: pathlib.Path, env: dict[str, str]
) -> None:
    (tmp_path / "lib" / "torch" / "profiler.py").write_text("import nothing_x")
    result = _profile(tmp_path, "pass", "--log-file", "run.jsonl", env=env)
    assert result.returncode == 1
    records = logs.read(tmp_path / "run.jsonl")
    assert records.data("inproc.begin")["error"] == "ImportError"
    assert records.data("profile.command")["exit_code"] == 1
    assert not records.of("inproc.end")
