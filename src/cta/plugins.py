"""Extension points: registries of trace adapters and comparison aspects.

A :class:`Registry` holds the plugins of one kind under their names. It
imports its built-in modules, and then every module of the ``cta.plugins``
entry-point group, the first time it is read, so callers never load anything
by hand. Built-in and third-party plugins register the same way, with the
``register_adapter`` and ``register_aspect`` class decorators (and
``cta.viz.registry.register_plot`` for plot kinds) run at import time.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import difflib
import importlib
from importlib import metadata
import logging
import pathlib
import threading
from typing import Protocol, TYPE_CHECKING, TypeVar

from cta import log

if TYPE_CHECKING:
    from cta import models

_log = log.get_logger(__name__)

ENTRY_POINT_GROUP = "cta.plugins"

T = TypeVar("T")
TAdapter = TypeVar("TAdapter", bound=type)
TAspect = TypeVar("TAspect", bound=type)
TProfiler = TypeVar("TProfiler", bound=type)

_entry_points_loaded = False
_loading = threading.local()


def load_entry_points() -> None:
    """Imports every ``cta.plugins`` entry point, once per process."""
    global _entry_points_loaded
    # A plugin that reads a registry during its import sees what is there.
    if _entry_points_loaded or getattr(_loading, "active", False):
        return
    _loading.active = True
    try:
        for entry_point in metadata.entry_points(group=ENTRY_POINT_GROUP):
            with _log.debug_span(
                "plugins.load",
                "plugin %s",
                entry_point.name,
                module=entry_point.value,
                package=_package(entry_point),
            ):
                entry_point.load()
        _entry_points_loaded = True
    finally:
        _loading.active = False


def _package(entry_point: metadata.EntryPoint) -> str | None:
    """Returns the name and version of the package with this plugin."""
    if entry_point.dist is None or not _log.is_enabled(logging.DEBUG):
        return None
    try:
        package = entry_point.dist.metadata
        return f"{package.get('Name')} {package.get('Version')}"
    except Exception:
        return None


class Registry(Mapping[str, T]):
    """Plugins of one kind, keyed by name, built-in ones first.

    Reading the registry (lookup, iteration, ``len``) first loads the built-in
    modules and the entry points. Registering only records the plugin, since it
    happens while a module is being imported. A plugin replaces a built-in of
    the same name and takes its position, whichever is imported first.
    Otherwise, registering a name again replaces the earlier plugin.

    Attributes:
        kind: What the registry holds, for error messages (``"adapter"``).
    """

    def __init__(self, kind: str, builtins: Sequence[str]) -> None:
        """Initialises an empty registry.

        Args:
            kind: What the registry holds, for error messages.
            builtins: Modules that register the built-in plugins when
                imported, in the order their plugins should be listed.
        """
        self.kind = kind
        self._builtins = tuple(builtins)
        self._loaded = False
        # Plugins (0) are searched first but keep the place of their built-in.
        self._layers = {
            module: layer
            for layer, module in enumerate(reversed(self._builtins), start=1)
        }
        self._items: collections.ChainMap[str, T] = collections.ChainMap(
            {}, *({} for _ in self._layers)
        )
        self._aliases: collections.ChainMap[str, str] = collections.ChainMap(
            {}, *({} for _ in self._layers)
        )

    def load(self) -> None:
        """Imports the built-in modules, then the entry points, once.

        No lock is held here: a thread that needs a module another thread is
        importing waits for it in the import system, which also retries an
        import that failed.
        """
        if not self._loaded:
            for module_name in self._builtins:
                importlib.import_module(module_name)
            self._loaded = True
        load_entry_points()

    def register(
        self,
        name: str,
        item: T,
        *,
        aliases: Iterable[str] = (),
        module: str | None = None,
    ) -> None:
        """Adds a plugin under a name and optional aliases.

        Args:
            name: Name of the plugin.
            item: The plugin.
            aliases: Other names that resolve to ``name``.
            module: Module the plugin comes from, which decides whether it is
                a built-in. Defaults to the ``__module__`` of ``item``.
        """
        source = module or getattr(item, "__module__", "")
        # Once loaded, registering a built-in again undoes an override.
        layer = 0 if self._loaded else self._layers.get(source, 0)
        self._items.maps[layer][name] = item
        for alias in aliases:
            self._aliases.maps[layer][alias] = name

    def resolve(self, name: str) -> str:
        """Returns the plugin name an alias stands for (or ``name`` itself).

        Args:
            name: A plugin name or alias.

        Returns:
            The registered name; unknown names are returned unchanged.
        """
        self.load()
        return self._aliases.get(name, name)

    def third_party(self) -> dict[str, str]:
        """Returns the module of each plugin that is not part of CTA.

        Returns:
            Plugin name -> module, with a note if it replaces a built-in.
        """
        self.load()
        modules: dict[str, str] = {}
        for name, item in self._items.items():
            module = str(getattr(item, "__module__", ""))
            if module.partition(".")[0] != "cta":
                is_replaced = any(
                    name in layer for layer in self._items.maps[1:]
                )
                note = " (replaces the built-in)" if is_replaced else ""
                modules[name] = f"{module}{note}"
        return modules

    def suggest(self, name: str) -> str | None:
        """Returns the registered name or alias closest to ``name``.

        Args:
            name: An unknown name.

        Returns:
            The closest known name or alias, or None if none is close.
        """
        self.load()
        matches = difflib.get_close_matches(
            name, [*self._items, *self._aliases], n=1
        )
        return matches[0] if matches else None

    def __getitem__(self, name: str) -> T:
        """Returns the plugin registered under a name or alias.

        Raises:
            KeyError: Nothing is registered under ``name``; the message names
                the closest match.
        """
        key = self.resolve(name)
        if key not in self._items:
            hint = self.suggest(name)
            raise KeyError(
                f"Unknown {self.kind} {name!r}."
                + (f" Did you mean {hint!r}?" if hint else "")
            )
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        """Iterates over the registered names in registration order."""
        self.load()
        return iter(list(self._items))

    def __len__(self) -> int:
        """Returns the number of registered plugins."""
        self.load()
        return len(self._items)


class TraceAdapter(Protocol):
    """Reads one trace format into Parquet tables.

    An adapter that also reads files outside ``artifact.paths`` can define
    ``referenced_paths(artifact) -> Iterable[pathlib.Path]``. The ingest cache
    then hashes those files too, so editing one invalidates the cached tables.

    Attributes:
        format_name: Name of the format, set at registration.
        version: Adapter version; part of the cache key, so bumping it
            invalidates cached tables.
    """

    format_name: str
    version: str

    def detect(self, path: pathlib.Path) -> bool:
        """Returns whether a file is a trace of this adapter's format.

        Args:
            path: The file to check.

        Returns:
            True if this adapter can ingest the file.
        """

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Converts an artifact's trace files into Parquet tables.

        Warn about the trace with ``cta.ingest.cache.warn``, which repeats the
        warning when the tables are read from the cache. ``cache.note`` and
        ``cache.debug_note`` do the same for log records.

        Args:
            artifact: The trace files to read.
            out_dir: Directory to write the tables to.

        Returns:
            Table name -> path of the written Parquet file.
        """


class Aspect(Protocol):
    """Computes one family of metrics across trial groups.

    Attributes:
        name: Registered name of the aspect.
        title: Human-readable title.
        required_formats: Trace formats the aspect needs.
        any_of_formats: If True, the aspect needs at least one of
            ``required_formats`` rather than all of them.
        default_enabled: If False, the aspect only runs when requested
            explicitly via ``aspects=`` / ``--aspects``.
        run_time_metrics: Metrics that follow the time of the whole run; see
            ``register_aspect``.
    """

    name: str
    title: str
    required_formats: tuple[str, ...]
    any_of_formats: bool
    default_enabled: bool
    required_tables: tuple[str, ...]
    any_of_tables: bool
    run_time_metrics: tuple[str, ...]

    def run(
        self,
        groups: tuple[models.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: models.AnalysisConfig,
    ) -> models.AspectResult:
        """Computes the aspect's metrics for all groups.

        Args:
            groups: The groups to compare; the first one is the baseline.
            tables: Group id -> one map of table name -> Parquet path per
                trial.
            config: The run's options.

        Returns:
            The aspect's result.
        """


class Profiler(Protocol):
    """Wraps a profiler tool or in-process library and emits CTA tables.

    See :mod:`cta.profiling.base` for the full subprocess, in-process and
    sidecar lifecycle protocols.

    Attributes:
        name: Registered name of the profiler.
        version: Profiler wrapper version.
        modes: Supported execution modes (``"subprocess"``, ``"inprocess"``,
            ``"sidecar"``).
        description: Short one-line description shown in ``cta list``.
    """

    name: str
    version: str
    description: str

    @property
    def modes(self) -> Sequence[str]:
        """Supported execution modes (subprocess, inprocess, sidecar)."""


# Built-in adapters, in detection order: the first adapter whose ``detect``
# accepts a file decides its format.
ADAPTERS: Registry[TraceAdapter] = Registry(
    "trace format",
    (
        "cta.adapters.cta.reader",
        "cta.adapters.chakra.reader",
        "cta.adapters.goal.reader",
        "cta.adapters.jax.reader",
        "cta.adapters.jtop.reader",
        "cta.adapters.kineto.reader",
        "cta.adapters.ncu.reader",
        "cta.adapters.nsys.reader",
        "cta.adapters.trtexec.reader",
    ),
)

# Built-in aspects, in report order.
ASPECTS: Registry[Aspect] = Registry(
    "aspect",
    (
        "cta.aspects.device.latency",
        "cta.aspects.device.kernels",
        "cta.aspects.device.overlap",
        "cta.aspects.device.os_runtime",
        "cta.aspects.device.roofline",
        "cta.aspects.device.cpu",
        "cta.aspects.distributed.critical_path",
        "cta.aspects.distributed.collectives",
        "cta.aspects.distributed.rank_skew",
        "cta.aspects.distributed.traffic",
        "cta.aspects.distributed.equivalence",
        "cta.aspects.edge.layer_fusion",
        "cta.aspects.edge.energy",
        "cta.aspects.network",
    ),
)

# Built-in wrapper profilers, in display order.
PROFILERS: Registry[Profiler] = Registry(
    "profiler",
    (
        "cta.profiling.profilers.nsys",
        "cta.profiling.profilers.ncu",
        "cta.profiling.profilers.tensorrt",
        "cta.profiling.profilers.jtop",
        "cta.profiling.profilers.kineto",
        "cta.profiling.profilers.jax",
        "cta.profiling.profilers.chakra",
        "cta.profiling.profilers.cprofile",
        "cta.profiling.profilers.perf",
    ),
)


def register_adapter(
    name: str, *, version: str = "1.0"
) -> Callable[[TAdapter], TAdapter]:
    """Returns a class decorator that registers a trace adapter.

    The decorator instantiates the class once, sets the instance's
    ``format_name`` and stores it in ``ADAPTERS`` under ``name``.

    Args:
        name: Format name to register the adapter under.
        version: Adapter version, used only when the class does not define
            a ``version`` attribute itself.

    Returns:
        The decorator; it returns the class unchanged.
    """

    def decorator(cls: TAdapter) -> TAdapter:
        """Instantiates and registers ``cls``; returns it unchanged."""
        instance = cls()
        instance.format_name = name
        instance.version = getattr(instance, "version", version)
        ADAPTERS.register(name, instance)
        return cls

    return decorator


def register_aspect(
    name: str,
    *,
    title: str,
    required_formats: tuple[str, ...],
    any_of_formats: bool = False,
    default_enabled: bool = True,
    required_tables: tuple[str, ...] = (),
    any_of_tables: bool = False,
    run_time_metrics: tuple[str, ...] = (),
) -> Callable[[TAspect], TAspect]:
    """Returns a class decorator that registers a comparison aspect.

    The decorator instantiates the class once, sets the given attributes on
    the instance and stores it in ``ASPECTS`` under ``name``.

    Args:
        name: Name to register the aspect under.
        title: Human-readable title.
        required_formats: Trace formats the aspect needs.
        any_of_formats: If True, the aspect needs at least one of
            ``required_formats`` rather than all of them.
        default_enabled: If False, the aspect only runs when requested.
        required_tables: Bare canonical table names the aspect consumes; used
            for table-based matching across canonical CTA bundles and raw
            traces.
        any_of_tables: If True, the aspect needs at least one of
            ``required_tables`` rather than all of them.
        run_time_metrics: Metrics that the cost of a regression can be
            estimated from: the run's time per unit of work, such as a step,
            or its rate, such as steps per second. Leave out the time of a
            part of the run, percentiles, and totals that grow with the
            length of the capture. The estimate also says what was measured
            if the aspect's scalars have ``runs``, ``total_steps`` and
            ``warmup_steps_skipped`` for each group.

    Returns:
        The decorator; it returns the class unchanged.
    """

    def decorator(cls: TAspect) -> TAspect:
        """Instantiates and registers ``cls``; returns it unchanged."""
        instance = cls()
        instance.name = name
        instance.title = title
        instance.required_formats = required_formats
        instance.any_of_formats = any_of_formats
        instance.default_enabled = default_enabled
        instance.required_tables = required_tables
        instance.any_of_tables = any_of_tables
        instance.run_time_metrics = run_time_metrics
        ASPECTS.register(name, instance)
        return cls

    return decorator


def register_profiler(
    name: str,
    *,
    aliases: Iterable[str] = (),
    version: str = "1.0",
) -> Callable[[TProfiler], TProfiler]:
    """Returns a class decorator that registers a wrapper profiler.

    The decorator instantiates the class once, sets its ``name`` and
    ``version`` attributes and stores it in ``PROFILERS`` under ``name``.

    Args:
        name: Profiler name to register under (e.g. ``"nsys"``).
        aliases: Optional alternate names that resolve to ``name``.
        version: Wrapper version, used when the class does not define one.

    Returns:
        The decorator; it returns the class unchanged.
    """

    def decorator(cls: TProfiler) -> TProfiler:
        """Instantiates and registers ``cls``; returns it unchanged."""
        instance = cls()
        instance.name = name
        instance.version = getattr(instance, "version", version)
        if not hasattr(instance, "description"):
            instance.description = ""
        PROFILERS.register(name, instance, aliases=aliases)
        return cls

    return decorator
