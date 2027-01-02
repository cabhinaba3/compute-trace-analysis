"""Content-addressed Parquet cache and per-run in-memory table session.

Each artifact is ingested once per content digest. An entry directory holds
one Parquet file per table plus a ``_meta.json`` that lists them. During a
comparison run, :func:`table_session` caches freshly ingested and loaded
Polars DataFrames in RAM so multiple aspects share them without re-reading
Parquet files from disk.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Iterator
import contextlib
import contextvars
import hashlib
import logging
import os
import pathlib
import shutil
import tempfile
import threading
from typing import Any, NamedTuple

import orjson
import polars as pl

from cta import log
from cta import models
from cta import plugins

_log = log.get_logger(__name__)
# For notes of an adapter that is called directly, without the cache.
_adapters_log = log.get_logger("cta.adapters")

_FULL_HASH_LIMIT = 4 * 1024 * 1024  # 4 MiB
_INTERIOR_SAMPLES = 14
# 64 KiB samples (head, interior, tail) stand in for multi-GB files.
_SAMPLE_CHUNK = 64 * 1024
_READ_CHUNK = 262144  # 256 KiB


class TableSession:
    """Thread-safe in-memory cache of Parquet tables and slices for one run."""

    __slots__ = ("_tables", "_slices", "_lock")

    def __init__(self) -> None:
        """Initialises an empty per-run table and slice cache."""
        self._tables: dict[pathlib.Path, pl.DataFrame] = {}
        self._slices: dict[
            tuple[Any, ...], tuple[tuple[pl.DataFrame, ...], Any]
        ] = {}
        self._lock = threading.Lock()

    def put(self, path: pathlib.Path, df: pl.DataFrame) -> None:
        """Records an already-materialized table under its resolved path."""
        key = path.resolve()
        with self._lock:
            self._tables[key] = df

    def read(self, path: pathlib.Path) -> pl.DataFrame:
        """Returns the table from RAM if cached, else reads Parquet once."""
        key = path.resolve()
        with self._lock:
            hit = self._tables.get(key)
        if hit is not None:
            return hit
        with _log.debug_span(
            "table.read", "table %s", key.stem, entry=key.parent.name[:8]
        ) as span:
            df = pl.read_parquet(key, glob=False)
            span.set(rows=df.height)
        with self._lock:
            return self._tables.setdefault(key, df)

    def rekey(self, old: pathlib.Path, new: pathlib.Path) -> None:
        """Moves a cached table from ``old`` to ``new`` after a rename."""
        old_key = old.resolve()
        new_key = new.resolve()
        with self._lock:
            df = self._tables.pop(old_key, None)
            if df is not None:
                self._tables[new_key] = df

    def get_or_compute_slice(
        self,
        frames: tuple[pl.DataFrame, ...],
        options: tuple[Any, ...],
        fn: Callable[[], Any],
    ) -> Any:
        """Returns a memoized step/kernel slice result for this run.

        Args:
            frames: The frames being sliced, matched by identity.
            options: The other inputs of the slice.
            fn: Computes the slice on a miss.

        Returns:
            The slice of these frames with these options.
        """
        key = (*map(id, frames), *options)
        with self._lock:
            entry = self._slices.get(key)
        if entry is None:
            value = fn()
            with self._lock:
                # Holding the frames keeps their ids from being reused.
                entry = self._slices.setdefault(key, (frames, value))
        return entry[1]


_ACTIVE_SESSION: contextvars.ContextVar[TableSession | None] = (
    contextvars.ContextVar("cta_table_session", default=None)
)


@contextlib.contextmanager
def table_session() -> Iterator[TableSession]:
    """Activates an in-memory :class:`TableSession` for the enclosed block."""
    existing = _ACTIVE_SESSION.get()
    if existing is not None:
        yield existing
        return
    session = TableSession()
    token = _ACTIVE_SESSION.set(session)
    try:
        yield session
    finally:
        _ACTIVE_SESSION.reset(token)


def put_table(path: pathlib.Path, df: pl.DataFrame) -> None:
    """Stores ``df`` in the active run session if one is open."""
    session = _ACTIVE_SESSION.get()
    if session is not None:
        session.put(path, df)


def read_table(path: pathlib.Path) -> pl.DataFrame:
    """Reads a Parquet table, reusing the active run session when open."""
    session = _ACTIVE_SESSION.get()
    if session is not None:
        return session.read(path)
    return pl.read_parquet(path, glob=False)


def active_session() -> TableSession | None:
    """Returns the currently active :class:`TableSession`, or None."""
    return _ACTIVE_SESSION.get()


# The notes of one trace, and those with the same event, by level.
_MAX_NOTES = 200
_MAX_REPEATS = {logging.INFO: 3, logging.DEBUG: 20}


class _Notes(NamedTuple):
    """What an adapter noted about the trace it is reading."""

    logger: log.EventLogger
    saved: list[dict[str, Any]]
    counts: collections.Counter[tuple[int, str]]
    left_out: collections.Counter[tuple[int, str]]


_NOTES: contextvars.ContextVar[_Notes | None] = contextvars.ContextVar(
    "cta_ingest_notes", default=None
)
_INGEST_WARNINGS: contextvars.ContextVar[list[str] | None] = (
    contextvars.ContextVar("cta_ingest_warnings", default=None)
)
_WARNING_LABEL: contextvars.ContextVar[str] = contextvars.ContextVar(
    "cta_warning_label", default=""
)


def warn(message: str) -> None:
    """Issues a ``cta.log.CtaWarning`` about a trace.

    Adapters use this instead of ``warnings.warn``. The warning is saved with
    the tables and repeated whenever they are read from the cache.

    Args:
        message: The warning text.
    """
    recorded = _INGEST_WARNINGS.get()
    if recorded is not None:
        recorded.append(message)
    label = _WARNING_LABEL.get()
    text = f"{label}: {message}" if label else message
    log.warn("ingest.warning", "%s", text)


def note(event: str, msg: str, /, *args: object, **fields: object) -> None:
    """Logs a decision of an adapter that explains a result, at INFO.

    The note is saved with the tables, also when nothing is logged, and logged
    again whenever they are read from the cache, with ``from_cache=true``. Call
    it from the thread that runs ``ingest``. Of an event that comes back for
    many files, only the first few are logged, and the rest are counted.

    Args:
        event: Name of the event, such as ``my_format.steps_guessed``.
        msg: The message, with ``%`` placeholders for ``args``.
        *args: Arguments of the message.
        **fields: Fields of the record.
    """
    _note(logging.INFO, event, msg, args, fields)


def debug_note(
    event: str, msg: str, /, *args: object, **fields: object
) -> None:
    """Logs a detail like :func:`note`, at DEBUG."""
    _note(logging.DEBUG, event, msg, args, fields)


def _note(
    level: int,
    event: str,
    msg: str,
    args: tuple[object, ...],
    fields: dict[str, Any],
) -> None:
    notes = _NOTES.get()
    if notes is None:
        emit = (
            _adapters_log.info if level == logging.INFO else _adapters_log.debug
        )
        emit(event, msg, *args, **fields)
        return
    notes.counts[level, event] += 1
    if (
        notes.counts[level, event] <= _MAX_REPEATS[level]
        and len(notes.saved) < _MAX_NOTES - 1
    ):
        _save_note(notes, level, event, msg, args, fields)
    else:
        notes.left_out[level, event] += 1


def _save_note(
    notes: _Notes,
    level: int,
    event: str,
    msg: str,
    args: tuple[object, ...],
    fields: dict[str, Any],
) -> None:
    emit = notes.logger.info if level == logging.INFO else notes.logger.debug
    emit(event, msg, *args, **fields)
    saved = log.storable(event, msg, args, fields)
    notes.saved.append({**saved, "detail": level == logging.DEBUG})


@contextlib.contextmanager
def notes_of(adapter: plugins.TraceAdapter) -> Iterator[list[dict[str, Any]]]:
    """Collects the notes of an adapter, which log under its module's name.

    Args:
        adapter: The adapter that runs inside the block.

    Yields:
        The notes, as they are saved in the cache.
    """
    notes = _Notes(
        log.get_logger(str(type(adapter).__module__)),
        [],
        collections.Counter(),
        collections.Counter(),
    )
    token = _NOTES.set(notes)
    try:
        yield notes.saved
        if notes.left_out:
            _save_note(
                notes,
                max(level for level, _ in notes.left_out),
                "notes.left_out",
                "%d more notes of these kinds",
                (notes.left_out.total(),),
                {
                    "count_by_event": {
                        e: n for (_, e), n in notes.left_out.items()
                    }
                },
            )
    finally:
        _NOTES.reset(token)


def _repeat_notes(
    adapter: plugins.TraceAdapter, notes: list[dict[str, Any]]
) -> None:
    """Logs saved notes again.

    Anyone can write a cache, so a note is never logged above INFO and can't
    replace the fields that say which trace it is about.
    """
    logger = log.get_logger(str(type(adapter).__module__))
    reserved = {*log.current_fields(), "exc_info"}
    for saved in notes:
        emit = logger.debug if saved["detail"] else logger.info
        fields = {
            name: value
            for name, value in saved["data"].items()
            if name not in reserved
        } | {"from_cache": True}
        emit(saved["event"], "%s", saved["msg"], **fields)


def compute_artifact_digest(
    artifact: models.TraceArtifact,
    adapter_version: str,
    extra_paths: Iterable[pathlib.Path] = (),
) -> str:
    """Computes the cache key of an artifact from its files and adapter.

    Files up to 4 MiB are hashed in full. Larger files are sampled, so their
    modification time is hashed as well to catch edits between the samples.

    Args:
        artifact: The trace files to key.
        adapter_version: Version of the adapter that reads them.
        extra_paths: Other files the artifact's tables are read from, such
            as the tables a CTA bundle manifest lists.

    Returns:
        A 32-character hex digest.
    """
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(
        f"{artifact.format}:{adapter_version}:{artifact.world_size}".encode()
    )
    for path in [*sorted(artifact.paths), *sorted(extra_paths)]:
        _hash_file(hasher, path)
    return hasher.hexdigest()


def _hash_file(hasher: hashlib.blake2b, path: pathlib.Path) -> None:
    stat = path.stat()
    size = stat.st_size
    hasher.update(f"{path.name}:{size}".encode())
    with path.open("rb") as fh:
        if size <= _FULL_HASH_LIMIT:
            while chunk := fh.read(_READ_CHUNK):
                hasher.update(chunk)
            return
        hasher.update(f":{stat.st_mtime_ns}".encode())
        hasher.update(fh.read(_SAMPLE_CHUNK))
        for i in range(1, _INTERIOR_SAMPLES + 1):
            fh.seek(size * i // (_INTERIOR_SAMPLES + 1))
            hasher.update(fh.read(_SAMPLE_CHUNK))
        fh.seek(max(0, size - _SAMPLE_CHUNK))
        hasher.update(fh.read(_SAMPLE_CHUNK))


# When an entry was written, and its metadata.
_Written = tuple[int, dict[str, Any]]


class CacheStore:
    """A directory of ingested trace tables, keyed by artifact digest."""

    def __init__(self, root: pathlib.Path = pathlib.Path(".cta_cache")) -> None:
        """Initialises the cache store rooted at ``root``."""
        self.root = root
        self._locks_guard = threading.Lock()
        self._digest_locks: dict[str, threading.Lock] = {}
        self._entries_lock = threading.Lock()
        self._entries: dict[tuple[str, ...], list[_Written]] | None = None

    def _lock_for(self, digest: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._digest_locks.get(digest)
            if lock is None:
                lock = threading.Lock()
                self._digest_locks[digest] = lock
            return lock

    def entry_dir(self, digest: str) -> pathlib.Path:
        """Returns ``<root>/<first two digest characters>/<digest>``."""
        return self.root / digest[:2] / digest

    def get_or_ingest(
        self,
        artifact: models.TraceArtifact,
        adapter: plugins.TraceAdapter,
        *,
        warning_label: str = "",
    ) -> dict[str, pathlib.Path]:
        """Returns the artifact's cached tables, ingesting them on a miss.

        The adapter writes into a private staging directory next to the
        entry. Its tables are then moved into the entry one by one and
        ``_meta.json`` is written last, so another process sharing the cache
        never sees an entry whose tables are incomplete.

        Args:
            artifact: The trace files.
            adapter: The adapter that reads them.
            warning_label: Text to put in front of the warnings about this
                trace. Python shows a text only once, so without it two
                traces with the same file name share one warning.

        Returns:
            The path of each table's Parquet file.
        """
        token = _WARNING_LABEL.set(warning_label)
        try:
            with log.fields(format=artifact.format):
                return self._get_or_ingest(artifact, adapter)
        finally:
            _WARNING_LABEL.reset(token)

    def _get_or_ingest(
        self, artifact: models.TraceArtifact, adapter: plugins.TraceAdapter
    ) -> dict[str, pathlib.Path]:
        with _log.debug_span("cache.key", "cache key") as span:
            referenced: list[pathlib.Path] = []
            digest = artifact.digest
            if not digest:
                referenced = _referenced_paths(adapter, artifact)
                digest = compute_artifact_digest(
                    artifact, adapter.version, referenced
                )
            if _log.is_enabled(logging.DEBUG):
                span.set(
                    entry=digest[:8],
                    digest=digest,
                    adapter_version=adapter.version,
                    world_size=artifact.world_size,
                    file_details=_describe_files(
                        [*artifact.paths, *referenced]
                    ),
                )
        with self._lock_for(digest):
            target_dir = self.entry_dir(digest)
            entry, problem = _read_entry(target_dir)
            if entry is not None:
                cached_paths, messages, notes = entry
                if _log.is_enabled(logging.INFO):
                    _log.info(
                        "cache.hit",
                        "read from the cache",
                        entry=digest[:8],
                        table_rows=_row_counts(cached_paths),
                    )
                _repeat_notes(adapter, notes)
                for message in messages:
                    warn(message)
                return cached_paths

            if _log.is_enabled(logging.INFO):
                _log.info(
                    "cache.miss",
                    "not read from the cache",
                    reason=problem or self._why_new(artifact, adapter.version),
                    entry=digest[:8],
                )
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dir = pathlib.Path(
                tempfile.mkdtemp(
                    prefix=f".{digest}.tmp.", dir=target_dir.parent
                )
            )
            recorded: list[str] = []
            token = _INGEST_WARNINGS.set(recorded)
            try:
                with (
                    notes_of(adapter) as notes,
                    _log.span(
                        "ingest.read",
                        "ingest of %d file(s)",
                        len(artifact.paths),
                        entry=digest[:8],
                    ) as span,
                ):
                    ingested_paths = adapter.ingest(artifact, stage_dir)
                    if _log.is_enabled(logging.INFO):
                        span.set(table_rows=_row_counts(ingested_paths))
                entry, _ = _read_entry(target_dir)
                if entry is not None:
                    _log.debug(
                        "cache.race",
                        "another process wrote the entry first; using that",
                        entry=digest[:8],
                    )
                    cached_paths = entry.tables
                    _rekey_session(ingested_paths, cached_paths)
                    return cached_paths
                return _publish(
                    artifact,
                    adapter,
                    ingested_paths,
                    recorded,
                    notes,
                    stage_dir,
                    target_dir,
                )
            finally:
                _INGEST_WARNINGS.reset(token)
                shutil.rmtree(stage_dir, ignore_errors=True)

    def _why_new(self, artifact: models.TraceArtifact, version: str) -> str:
        """Compares a trace that has no entry with the last one it had."""
        if artifact.digest:
            return "no entry for this digest"
        with self._entries_lock:
            if self._entries is None:
                self._entries = _entries_by_files(self.root)
        if not self._entries:
            return "the cache folder is new or empty"
        entries = self._entries.get(
            (artifact.format, *sorted(map(str, artifact.paths)))
        )
        if not entries:
            return "no entry for these files"
        # Other versions of CTA can use the same cache.
        _, meta = max(
            entries,
            key=lambda entry: (entry[1].get("version") == version, entry[0]),
        )
        if meta.get("version") != version:
            return (
                f"the adapter's version was {meta.get('version')} and is now "
                f"{version}"
            )
        if meta.get("world_size") != artifact.world_size:
            return (
                f"the world size was {meta.get('world_size')} and is now "
                f"{artifact.world_size}"
            )
        return "the files or their modification times have changed"

    def status(self) -> dict[str, int]:
        """Returns entry count and total byte size of the cache."""
        if not self.root.exists():
            return {"entries": 0, "bytes": 0}
        meta_paths = list(self.root.glob("*/*/_meta.json"))
        total_bytes = sum(
            path.stat().st_size
            for path in self.root.rglob("*")
            if path.is_file()
        )
        return {"entries": len(meta_paths), "bytes": total_bytes}

    def clear(self) -> int:
        """Deletes the whole cache directory and returns removed entry count."""
        entry_count = self.status()["entries"]
        if self.root.exists():
            shutil.rmtree(self.root)
        _log.debug(
            "cache.clear",
            "cleared the cache",
            entries=entry_count,
            folder=str(self.root.absolute()),
        )
        return entry_count


def _referenced_paths(
    adapter: plugins.TraceAdapter, artifact: models.TraceArtifact
) -> list[pathlib.Path]:
    referenced = getattr(adapter, "referenced_paths", None)
    if referenced is None:
        return []
    return list(referenced(artifact))


def _describe_files(paths: Iterable[pathlib.Path]) -> list[dict[str, Any]]:
    """Returns what the cache key depends on, apart from the content."""
    files = []
    for path in paths:
        with contextlib.suppress(OSError):
            stat = path.stat()
            files.append(
                {
                    "name": path.name,
                    "bytes": stat.st_size,
                    "modified_ns": stat.st_mtime_ns,
                }
            )
    return files


def _row_counts(
    table_paths: dict[str, pathlib.Path],
) -> dict[str, int | None]:
    """Returns the rows of each table, read from the Parquet footers."""
    counts: dict[str, int | None] = {}
    for name, path in table_paths.items():
        try:
            table = pl.scan_parquet(path, glob=False)
            counts[name] = table.select(pl.len()).collect().item()
        except (OSError, pl.exceptions.PolarsError):
            counts[name] = None
    return counts


def _entries_by_files(
    root: pathlib.Path,
) -> dict[tuple[str, ...], list[_Written]]:
    """Returns the metadata of all entries, by format and trace files."""
    entries: dict[tuple[str, ...], list[_Written]] = {}
    with contextlib.suppress(OSError):
        for meta_path in root.glob("*/*/_meta.json"):
            # A cache from someone else can hold anything.
            with contextlib.suppress(ValueError, KeyError, TypeError, OSError):
                meta = orjson.loads(meta_path.read_bytes())
                key = (meta["format"], *sorted(meta["sources"]))
                written = meta_path.stat().st_mtime_ns
                entries.setdefault(key, []).append((written, meta))
    return entries


class _Entry(NamedTuple):
    """What the cache holds of one trace."""

    tables: dict[str, pathlib.Path]
    warnings: list[str]
    notes: list[dict[str, Any]]


def _usable_notes(notes: object) -> list[dict[str, Any]]:
    """Returns the notes of an entry that have the form CTA writes."""
    if not isinstance(notes, list):
        return []
    return [
        {**item, "detail": item.get("detail") is not False}
        for item in notes[:_MAX_NOTES]
        if isinstance(item, dict)
        and isinstance(item.get("event"), str)
        and isinstance(item.get("msg"), str)
        and isinstance(item.get("data"), dict)
    ]


def _read_entry(target_dir: pathlib.Path) -> tuple[_Entry | None, str]:
    """Returns an entry, or None and why it is unusable.

    The entry is None if it is incomplete or lists a file outside its own
    folder, which CTA never writes but a cache from someone else can. The
    reason is empty if there is no entry at all.
    """
    meta_path = target_dir / "_meta.json"
    try:
        meta = orjson.loads(meta_path.read_bytes())
        cached_paths = {
            name: target_dir / file_name
            for name, file_name in meta["tables"].items()
        }
        messages = [str(message) for message in meta.get("warnings", [])]
        notes = _usable_notes(meta.get("notes"))
    except FileNotFoundError:
        return None, ""
    except (ValueError, KeyError, AttributeError, TypeError, OSError) as exc:
        return None, f"its entry can't be read ({type(exc).__name__})"
    entry_dir = target_dir.resolve()
    unusable = [
        name
        for name, path in cached_paths.items()
        if not path.is_file() or path.resolve().parent != entry_dir
    ]
    if unusable:
        return None, f"its entry lacks the table(s) {', '.join(unusable)}"
    if not cached_paths:
        return None, "its entry has no tables"
    return _Entry(cached_paths, messages, notes), ""


def _publish(
    artifact: models.TraceArtifact,
    adapter: plugins.TraceAdapter,
    ingested_paths: dict[str, pathlib.Path],
    messages: list[str],
    notes: list[dict[str, Any]],
    stage_dir: pathlib.Path,
    target_dir: pathlib.Path,
) -> dict[str, pathlib.Path]:
    target_dir.mkdir(exist_ok=True)
    file_names: dict[str, str] = {}
    table_paths: dict[str, pathlib.Path] = {}
    for name, ingested_path in ingested_paths.items():
        parquet_path = target_dir / f"{name}.parquet"
        if not ingested_path.resolve().is_relative_to(stage_dir.resolve()):
            staged_path = stage_dir / f".{name}.parquet"
            shutil.copy2(ingested_path, staged_path)
            ingested_path = staged_path
        os.replace(ingested_path, parquet_path)
        _rekey_session({name: ingested_path}, {name: parquet_path})
        file_names[name] = parquet_path.name
        table_paths[name] = parquet_path

    staged_meta_path = stage_dir / ".meta.json"
    staged_meta_path.write_bytes(
        orjson.dumps(
            {
                "format": artifact.format,
                "version": adapter.version,
                "world_size": artifact.world_size,
                "sources": [str(path) for path in artifact.paths],
                "tables": file_names,
                "warnings": messages,
                "notes": notes,
            },
            option=orjson.OPT_INDENT_2,
        )
    )
    os.replace(staged_meta_path, target_dir / "_meta.json")
    return table_paths


def _rekey_session(
    old_paths: dict[str, pathlib.Path], new_paths: dict[str, pathlib.Path]
) -> None:
    session = _ACTIVE_SESSION.get()
    if session is None:
        return
    for name, old_path in old_paths.items():
        if name in new_paths:
            session.rekey(old_path, new_paths[name])
