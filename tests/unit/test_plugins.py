"""Tests of the plugin registries: lazy loading, overriding and lookups."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import concurrent.futures
import importlib
import pathlib
import subprocess
import sys
import types

import pytest

from cta import plugins
from cta.viz import registry as viz_registry
from tests._fixtures import logs

_TWO_THREADS = """
import faulthandler
import os
import threading

from cta.viz import registry

barrier = threading.Barrier(2)


def ask(kind: str) -> None:
    barrier.wait()
    registry.get_kind(kind)


threads = [
    threading.Thread(target=ask, args=(kind,), daemon=True)
    for kind in ("breakdown", "heatmap")
]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join(timeout=5)
if any(thread.is_alive() for thread in threads):
    faulthandler.dump_traceback()
    print("HANG", flush=True)
else:
    print("ok", flush=True)
os._exit(0)
"""
_EIGHT_THREADS = """
import threading

from cta import plugins
from cta.export import writers
from cta.viz import registry

registries = [
    plugins.ADAPTERS,
    plugins.ASPECTS,
    plugins.PROFILERS,
    registry.PLOT_KINDS,
    writers.WRITERS,
]
barrier = threading.Barrier(8)
seen = []


def read(first):
    order = registries[first:] + registries[:first]
    barrier.wait()
    names = {plugin_kind.kind: list(plugin_kind) for plugin_kind in order}
    seen.append(names)


threads = [
    threading.Thread(target=read, args=(i % 5,), daemon=True) for i in range(8)
]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
expected = {plugin_kind.kind: list(plugin_kind) for plugin_kind in registries}
print(seen == [expected] * 8)
"""
_CUSTOM_PLUGIN = """
import cta


class Custom:
    pass


cta.register_adapter("nsys")(Custom)
cta.register_profiler("nsys")(Custom)
cta.register_profiler("perf")(Custom)


@cta.register_plot("traffic_delta", group="distributed", title="Custom")
def build(ctx, opts):
    pass


@cta.register_writer("pdf")
def write(report, out_dir):
    pass
"""


def _packages(modules: Iterable[str]) -> set[str]:
    """Returns the names of the packages that contain the modules."""
    return {name.rpartition(".")[0] for name in modules}


def _write_modules(directory: pathlib.Path, modules: Mapping[str, str]) -> None:
    """Writes modules and packages, as name -> code, to a directory."""
    for name, code in modules.items():
        path = directory / name.replace(".", "/")
        if name in _packages(modules):
            path /= "__init__"
        path.parent.mkdir(exist_ok=True)
        path.with_suffix(".py").write_text(code)


def _install(directory: pathlib.Path, modules: Mapping[str, str]) -> None:
    """Installs modules as ``cta.plugins`` entry points of a distribution.

    A package that contains one of the modules is not an entry point itself.
    """
    _write_modules(directory, modules)
    names = [name for name in modules if name not in _packages(modules)]
    dist_info = directory / "cta_test-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: cta-test\nVersion: 1.0\n")
    (dist_info / "entry_points.txt").write_text(
        "\n".join(["[cta.plugins]", *(f"{name} = {name}" for name in names)])
    )


def _registry(
    directory: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    builtins: Mapping[str, str] | None = None,
    entry_points: Mapping[str, str] | None = None,
    **shared: object,
) -> plugins.Registry[str]:
    """Returns a registry whose built-ins and plugins are modules on disk.

    Args:
        directory: Directory to write the modules to.
        monkeypatch: Restores the import state after the test.
        builtins: Built-in modules, as name -> code.
        entry_points: Installed plugin modules, as name -> code.
        **shared: Names the modules can use besides ``REGISTRY``.
    """
    builtins = builtins or {}
    entry_points = entry_points or {}
    registry: plugins.Registry[str] = plugins.Registry("thing", tuple(builtins))
    holder = types.ModuleType("cta_test_holder")
    holder.__dict__.update(shared, REGISTRY=registry)
    monkeypatch.setitem(sys.modules, "cta_test_holder", holder)
    header = f"from cta_test_holder import {', '.join(['REGISTRY', *shared])}\n"
    _write_modules(directory, {k: header + v for k, v in builtins.items()})
    _install(directory, {k: header + v for k, v in entry_points.items()})
    for name in [*builtins, *entry_points]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setattr(plugins, "_entry_points_loaded", False)
    return registry


def _run(code: str, directory: pathlib.Path) -> str:
    """Returns the output of code run by a new interpreter in a directory."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_registry_imports_its_builtins_on_first_lookup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry: plugins.Registry[str] = plugins.Registry(
        "thing", ("cta_test_builtin",)
    )
    holder = types.ModuleType("cta_test_holder")
    holder.__dict__["REGISTRY"] = registry
    monkeypatch.setitem(sys.modules, "cta_test_holder", holder)
    (tmp_path / "cta_test_builtin.py").write_text(
        "import cta_test_holder\n"
        "cta_test_holder.REGISTRY.register('builtin', 'v', aliases=['b'])\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "cta_test_builtin", raising=False)

    assert "cta_test_builtin" not in sys.modules
    assert registry["b"] == "v"
    assert "cta_test_builtin" in sys.modules
    assert list(registry) == ["builtin"]


def test_first_registration_overrides_the_builtin_in_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = """
REGISTRY.register("first", "builtin", aliases=("alias",), module=__name__)
REGISTRY.register("last", "other", module=__name__)
"""
    registry = _registry(tmp_path, monkeypatch, builtins={"cta_test_a": code})
    registry.register("first", "custom")
    assert list(registry) == ["first", "last"]
    assert registry["first"] == registry["alias"] == "custom"
    registry.register("first", "builtin", module="cta_test_a")
    assert registry["first"] == "builtin"


def test_failed_builtin_import_can_be_retried(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    early = "REGISTRY.register('early', 'cached', module=__name__)"
    late = """
REGISTRY.register("name", "value", module=__name__)
if FAILURES:
    raise FAILURES.pop()
REGISTRY.register("late", "value", module=__name__)
"""
    registry = _registry(
        tmp_path,
        monkeypatch,
        builtins={"cta_test_a": early, "cta_test_b": late},
        FAILURES=[ImportError("interrupted")],
    )
    registry.register("extra", "custom")
    with pytest.raises(ImportError, match="interrupted"):
        registry["extra"]
    assert registry["extra"] == "custom"
    assert list(registry) == ["early", "name", "late", "extra"]


def test_failed_entry_point_is_retried_without_recursive_loading(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = """
REGISTRY.register("nested", "value")
assert list(REGISTRY) == ["nested"]
if FAILURES:
    raise FAILURES.pop()
VALUE = "plugin"
"""
    extension = """
import cta_test_plugin
REGISTRY.register("name", cta_test_plugin.VALUE)
"""
    registry = _registry(
        tmp_path,
        monkeypatch,
        entry_points={
            "cta_test_plugin": plugin,
            "cta_test_extension": extension,
        },
        FAILURES=[ImportError("interrupted")],
    )
    with pytest.raises(ImportError, match="interrupted"):
        registry.load()
    assert dict(registry) == {"nested": "value", "name": "plugin"}


def test_concurrent_lookup_waits_for_all_builtins(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = """
REGISTRY.register("first", "one", module=__name__)
LOOKUPS.append(POOL.submit(REGISTRY.get, "last"))
wait(LOOKUPS, timeout=0.2)
REGISTRY.register("last", "two", module=__name__)
"""
    lookups: list[concurrent.futures.Future[str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        registry = _registry(
            tmp_path,
            monkeypatch,
            builtins={"cta_test_a": code},
            LOOKUPS=lookups,
            POOL=pool,
            wait=concurrent.futures.wait,
        )
        registry.load()
        assert lookups[0].result(timeout=10) == "two"


def test_concurrent_get_kind_waits_for_the_module_of_the_kind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = """
import cta


@cta.register_plot("cta_test_kind", group="overview", title="Test")
def build(ctx, opts):
    return helper()


LOOKUPS.append(POOL.submit(get_kind, "cta_test_kind"))
finished = wait(LOOKUPS, timeout=0.2).done
"""
    lookups: list[concurrent.futures.Future[viz_registry.PlotKind]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        _registry(
            tmp_path,
            monkeypatch,
            builtins={"cta_test_a": code},
            LOOKUPS=lookups,
            POOL=pool,
            get_kind=viz_registry.get_kind,
            wait=concurrent.futures.wait,
        )
        monkeypatch.setitem(
            viz_registry._BUILTIN_KIND_MODULES, "cta_test_kind", "cta_test_a"
        )
        module = importlib.import_module("cta_test_a")
        kind = lookups[0].result(timeout=10)
    del viz_registry.PLOT_KINDS._items["cta_test_kind"]
    assert kind.build is module.build
    assert not module.finished


def test_first_plots_from_two_threads_do_not_deadlock(
    tmp_path: pathlib.Path,
) -> None:
    assert _run(_TWO_THREADS, tmp_path) == "ok"


def test_first_lookups_from_eight_threads_are_complete(
    tmp_path: pathlib.Path,
) -> None:
    assert _run(_EIGHT_THREADS, tmp_path) == "True"


def test_lookup_waits_for_a_plugin_that_reads_the_registry(
    tmp_path: pathlib.Path,
) -> None:
    package = """
from __main__ import REGISTRY, THREAD

list(REGISTRY)
THREAD.start()
THREAD.join(timeout=0.5)
list(REGISTRY)
import cta_test_plugin.cta_format

REGISTRY.register("late", "value")
"""
    code = """
import threading

from cta import plugins


def import_plugin():
    import cta_test_plugin.cta_format


REGISTRY = plugins.Registry("thing", ())
THREAD = threading.Thread(target=import_plugin, daemon=True)
print(*REGISTRY)
THREAD.join()
"""
    _install(
        tmp_path,
        {"cta_test_plugin": package, "cta_test_plugin.cta_format": ""},
    )
    assert _run(code, tmp_path) == "late"


def test_package_can_read_a_registry_before_it_defines_its_names(
    tmp_path: pathlib.Path,
) -> None:
    package = """
from cta import plugins

FORMATS = sorted(plugins.ADAPTERS)
VERSION = "1.2"
"""
    plugin = """
import cta
from cta_test_plugin import VERSION


@cta.register_adapter("cta_test_format", version=VERSION)
class Custom:
    pass
"""
    code = """
from cta import plugins

print(plugins.ADAPTERS["cta_test_format"].version)
"""
    _install(
        tmp_path,
        {"cta_test_plugin": package, "cta_test_plugin.cta_format": plugin},
    )
    assert _run(code, tmp_path) == "1.2"


def test_package_that_reads_a_registry_sees_all_installed_plugins(
    tmp_path: pathlib.Path,
) -> None:
    package = """
from cta import plugins

FORMATS = sorted(plugins.ADAPTERS)
"""
    plugin = """
import cta


@cta.register_adapter(__name__)
class Custom:
    pass
"""
    code = """
import cta_test_plugin

print(*(name for name in cta_test_plugin.FORMATS if "cta_test" in name))
"""
    _install(
        tmp_path,
        {
            "cta_test_plugin": package,
            "cta_test_plugin.cta_format": plugin,
            "cta_test_other": plugin,
        },
    )
    assert _run(code, tmp_path) == "cta_test_other cta_test_plugin.cta_format"


@pytest.mark.parametrize(
    ("first_import", "lookup"),
    [
        ("cta.adapters.nsys.reader", "type(plugins.ADAPTERS['nsys'])"),
        ("cta.profiling.profilers.nsys", "type(plugins.PROFILERS['nsys'])"),
        ("cta.plugins", "type(plugins.PROFILERS['perf'])"),
        ("cta.plugins", "registry.get_kind('heatmap').build"),
        ("cta_test_plugin", "registry.PLOT_KINDS['heatmap'].build"),
        ("cta_test_plugin", "writers.WRITERS['pdf']"),
    ],
)
def test_installed_plugin_overrides_the_builtin(
    first_import: str, lookup: str, tmp_path: pathlib.Path
) -> None:
    code = f"""
import {first_import}
from cta import plugins
from cta.export import writers
from cta.viz import registry

print({lookup}.__module__)
"""
    _install(tmp_path, {"cta_test_plugin": _CUSTOM_PLUGIN})
    assert _run(code, tmp_path) == "cta_test_plugin"


def test_failed_builtin_does_not_lose_one_imported_earlier(
    tmp_path: pathlib.Path,
) -> None:
    code = """
import sys

from cta import plugins

sys.modules["cta.adapters.nsys.reader"] = None
try:
    import cta.adapters.chakra.reader

    plugins.ADAPTERS.load()
except ImportError:
    del sys.modules["cta.adapters.nsys.reader"]
print(*plugins.ADAPTERS)
"""
    assert _run(code, tmp_path) == (
        "cta chakra chakra_host goal jax jtop kineto ncu nsys "
        "trtexec_timing trtexec_profile trtexec_engine"
    )


def test_registering_after_the_builtins_overrides_them() -> None:
    registry: plugins.Registry[str] = plugins.Registry("thing", ())
    registry.register("name", "built-in", aliases=("alias",))
    registry.register("name", "plugin")
    assert registry["name"] == "plugin"
    assert registry["alias"] == "plugin"
    assert registry.resolve("alias") == "name"


def test_unknown_names_raise_with_the_closest_match() -> None:
    registry: plugins.Registry[str] = plugins.Registry("trace format", ())
    registry.register("kineto", "adapter")
    with pytest.raises(KeyError, match="Did you mean 'kineto'"):
        registry["kinetto"]
    assert "kinetto" not in registry
    assert "kineto" in registry


def test_builtin_registries_list_every_builtin_plugin() -> None:
    assert {"cta", "chakra", "goal", "kineto", "nsys"} <= set(plugins.ADAPTERS)
    assert {"latency", "kernels", "cpu", "critical_path"} <= set(
        plugins.ASPECTS
    )
    assert {
        "nsys",
        "ncu",
        "tensorrt",
        "jtop",
        "kineto",
        "jax",
        "chakra",
        "cprofile",
        "perf",
    } <= set(plugins.PROFILERS)


def test_plugin_import_is_logged_with_its_package(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _registry(
        tmp_path, monkeypatch, entry_points={"cta_test_plugin": ""}
    )
    with logs.recorded() as records:
        registry.load()
    loaded = [
        r["data"]
        for r in records.of("plugins.load")
        if r["data"]["module"] == "cta_test_plugin"
    ]
    assert [data["package"] for data in loaded] == ["cta-test 1.0"]


@pytest.mark.filterwarnings("error")
def test_plugin_of_a_package_without_metadata_still_loads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _registry(
        tmp_path,
        monkeypatch,
        entry_points={"cta_test_plugin": 'REGISTRY.register("name", "value")'},
    )
    (tmp_path / "cta_test-1.0.dist-info" / "METADATA").unlink()
    with logs.recorded() as records:
        assert dict(registry) == {"name": "value"}
    assert records.of("plugins.load")


def test_third_party_lists_plugins_and_what_they_replace(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtin = """
def make(name):
    return type(name, (), {"__module__": "cta.adapters.demo"})
REGISTRY.register("kept", make("Kept"), module=__name__)
REGISTRY.register("replaced", make("Replaced"), module=__name__)
"""
    plugin = """
class New:
    pass
REGISTRY.register("replaced", New)
REGISTRY.register("new", New)
"""
    registry = _registry(
        tmp_path,
        monkeypatch,
        builtins={"cta_test_builtin": builtin},
        entry_points={"cta_test_plugin": plugin},
    )
    assert registry.third_party() == {
        "replaced": "cta_test_plugin (replaces the built-in)",
        "new": "cta_test_plugin",
    }
