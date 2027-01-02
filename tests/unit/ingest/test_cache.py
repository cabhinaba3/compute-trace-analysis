"""Tests for the Parquet cache and in-memory table session."""

from __future__ import annotations

import json
import os
import pathlib
import threading

import polars as pl
import pytest

from cta import log
from cta import models
from cta import plugins
from cta.adapters import common
from cta.ingest import cache
from tests._fixtures import logs

_DIGEST = "ab" * 16


class _BlockingAdapter:
    format_name = "fake"
    version = "1.0"

    def __init__(self, barrier: threading.Barrier) -> None:
        self._barrier = barrier

    def detect(self, path: pathlib.Path) -> bool:
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        paths = common.write_tables(out_dir, {"demo": pl.DataFrame({"x": [1]})})
        self._barrier.wait(timeout=10)
        self._barrier.wait(timeout=10)
        return paths


class _FailingAdapter:
    format_name = "fake"
    version = "1.0"

    def detect(self, path: pathlib.Path) -> bool:
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        common.write_tables(out_dir, {"demo": pl.DataFrame({"x": [1]})})
        raise RuntimeError("ingest failed")


class _WritingAdapter:
    format_name = "fake"
    version = "1.0"

    def detect(self, path: pathlib.Path) -> bool:
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        return common.write_tables(
            out_dir, {"demo": pl.DataFrame({"x": [1, 2]})}
        )


class _WarningAdapter(_WritingAdapter):
    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        cache.warn("demo: no step markers")
        return super().ingest(artifact, out_dir)


class _RacingAdapter:
    format_name = "fake"
    version = "1.0"

    def __init__(self, rival: cache.CacheStore) -> None:
        self._rival = rival

    def detect(self, path: pathlib.Path) -> bool:
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        paths = common.write_tables(
            out_dir, {"demo": pl.DataFrame({"x": [1, 2]})}
        )
        rival = threading.Thread(
            target=self._rival.get_or_ingest,
            args=(artifact, _WritingAdapter()),
        )
        rival.start()
        rival.join(timeout=10)
        return paths


def _artifact() -> models.TraceArtifact:
    return models.TraceArtifact(format="fake", paths=(), digest=_DIGEST)


def test_table_session_serves_ingested_tables_from_ram(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = pl.DataFrame({"x": [1, 2, 3]})
    read_calls = 0
    real_read = pl.read_parquet

    def counting_read(*args: object, **kwargs: object) -> pl.DataFrame:
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl, "read_parquet", counting_read)

    with cache.table_session():
        paths = common.write_tables(tmp_path / "t", {"demo": df})
        loaded = cache.read_table(paths["demo"])
        assert loaded.equals(df)
        assert read_calls == 0

    with cache.table_session():
        loaded1 = cache.read_table(paths["demo"])
        loaded2 = cache.read_table(paths["demo"])
        assert loaded1.equals(df) and loaded2.equals(df)
        assert read_calls == 1


def test_entry_is_hidden_until_concurrent_ingests_finish(
    tmp_path: pathlib.Path,
) -> None:
    barrier = threading.Barrier(3)
    adapter = _BlockingAdapter(barrier)
    stores = [cache.CacheStore(tmp_path), cache.CacheStore(tmp_path)]
    results: list[dict[str, pathlib.Path]] = []
    errors: list[BaseException] = []

    def run(store: cache.CacheStore) -> None:
        try:
            results.append(store.get_or_ingest(_artifact(), adapter))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(s,)) for s in stores]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=10)
    entry_dir = stores[0].entry_dir(_DIGEST)
    assert not entry_dir.exists() or not any(entry_dir.iterdir())
    barrier.wait(timeout=10)
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    assert len(results) == 2
    for paths in results:
        assert paths["demo"].parent == entry_dir
        assert pl.read_parquet(paths["demo"])["x"].to_list() == [1]
    assert sorted(p.name for p in entry_dir.parent.iterdir()) == [_DIGEST]
    assert stores[0].status()["entries"] == 1


def test_failed_ingest_leaves_no_entry_or_staging(
    tmp_path: pathlib.Path,
) -> None:
    store = cache.CacheStore(tmp_path)
    with pytest.raises(RuntimeError, match="ingest failed"):
        store.get_or_ingest(_artifact(), _FailingAdapter())
    assert list(store.entry_dir(_DIGEST).parent.iterdir()) == []
    assert store.status()["entries"] == 0


def test_ingest_replaces_an_entry_with_missing_tables(
    tmp_path: pathlib.Path,
) -> None:
    store = cache.CacheStore(tmp_path)
    entry_dir = store.entry_dir(_DIGEST)
    entry_dir.mkdir(parents=True)
    (entry_dir / "_meta.json").write_text(
        '{"tables": {"demo": "demo.parquet"}}'
    )
    paths = store.get_or_ingest(_artifact(), _WritingAdapter())
    assert pl.read_parquet(paths["demo"])["x"].to_list() == [1, 2]


@pytest.mark.parametrize("planted", ["absolute", "parent", "symlink"])
def test_entry_pointing_outside_the_cache_is_ingested_again(
    tmp_path: pathlib.Path, planted: str
) -> None:
    outside = tmp_path / "outside.parquet"
    pl.DataFrame({"secret": [1]}).write_parquet(outside)
    store = cache.CacheStore(tmp_path / "cache")
    entry_dir = store.entry_dir(_DIGEST)
    entry_dir.mkdir(parents=True)
    (entry_dir / "link.parquet").symlink_to(outside)
    file_name = {
        "absolute": str(outside),
        "parent": "../../../outside.parquet",
        "symlink": "link.parquet",
    }[planted]
    assert (entry_dir / file_name).samefile(outside)
    (entry_dir / "_meta.json").write_text(
        json.dumps({"tables": {"demo": file_name}})
    )

    for adapter in (_WritingAdapter(), _FailingAdapter()):
        paths = store.get_or_ingest(_artifact(), adapter)
        assert pl.read_parquet(paths["demo"])["x"].to_list() == [1, 2]

    assert pl.read_parquet(outside).columns == ["secret"]


def test_cache_reached_through_a_linked_folder_is_used(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "disk").mkdir()
    link = tmp_path / "cache"
    link.symlink_to(tmp_path / "disk", target_is_directory=True)
    store = cache.CacheStore(link)
    store.get_or_ingest(_artifact(), _WritingAdapter())

    paths = store.get_or_ingest(_artifact(), _FailingAdapter())

    assert pl.read_parquet(paths["demo"])["x"].to_list() == [1, 2]


def test_cached_entry_repeats_only_the_warnings_of_its_adapter(
    tmp_path: pathlib.Path,
) -> None:
    quiet = models.TraceArtifact(format="fake", paths=(), digest="cd" * 16)
    for _ in range(3):
        store = cache.CacheStore(tmp_path)
        with pytest.warns(RuntimeWarning) as caught:
            store.get_or_ingest(_artifact(), _WarningAdapter())
            store.get_or_ingest(quiet, _WritingAdapter())
        assert [str(w.message) for w in caught] == ["demo: no step markers"]


def test_warning_label_is_not_saved_with_the_entry(
    tmp_path: pathlib.Path,
) -> None:
    store = cache.CacheStore(tmp_path)
    with pytest.warns(log.CtaWarning) as caught:
        for label in ("base", "cand"):
            store.get_or_ingest(
                _artifact(), _WarningAdapter(), warning_label=label
            )
        cache.warn("50% of demo")
        store.get_or_ingest(_artifact(), _WarningAdapter())
    assert [str(w.message) for w in caught] == [
        "base: demo: no step markers",
        "cand: demo: no step markers",
        "50% of demo",
        "demo: no step markers",
    ]


@pytest.mark.filterwarnings("error")
def test_entry_without_saved_warnings_is_still_read(
    tmp_path: pathlib.Path,
) -> None:
    store = cache.CacheStore(tmp_path)
    store.get_or_ingest(_artifact(), _WritingAdapter())
    meta_path = store.entry_dir(_DIGEST) / "_meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["warnings"]
    meta_path.write_text(json.dumps(meta))
    paths = store.get_or_ingest(_artifact(), _FailingAdapter())
    assert pl.read_parquet(paths["demo"])["x"].to_list() == [1, 2]


def test_cached_tables_stay_in_session_ram_under_entry_paths(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_calls = 0
    real_read = pl.read_parquet

    def counting_read(*args: object, **kwargs: object) -> pl.DataFrame:
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl, "read_parquet", counting_read)
    store = cache.CacheStore(tmp_path)
    with cache.table_session() as session:
        paths = store.get_or_ingest(_artifact(), _WritingAdapter())
        assert cache.read_table(paths["demo"])["x"].to_list() == [1, 2]
        assert read_calls == 0
        assert list(session._tables) == [paths["demo"].resolve()]


def test_sampled_digest_changes_when_an_unsampled_byte_changes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "_FULL_HASH_LIMIT", 1024)
    monkeypatch.setattr(cache, "_SAMPLE_CHUNK", 16)
    trace = tmp_path / "trace.bin"
    data = bytearray(4096)
    trace.write_bytes(data)
    os.utime(trace, ns=(1_000_000_000, 1_000_000_000))
    artifact = models.TraceArtifact(format="fake", paths=(trace,))
    before = cache.compute_artifact_digest(artifact, "1.0")

    data[100] = 1
    trace.write_bytes(data)
    os.utime(trace, ns=(2_000_000_000, 2_000_000_000))
    after = cache.compute_artifact_digest(artifact, "1.0")

    assert before != after


def test_full_hash_digest_ignores_mtime(tmp_path: pathlib.Path) -> None:
    trace = tmp_path / "trace.bin"
    trace.write_bytes(b"trace")
    artifact = models.TraceArtifact(format="fake", paths=(trace,))
    os.utime(trace, ns=(1, 1))
    before = cache.compute_artifact_digest(artifact, "1.0")
    os.utime(trace, ns=(2, 2))
    assert cache.compute_artifact_digest(artifact, "1.0") == before


def test_digest_covers_extra_paths(tmp_path: pathlib.Path) -> None:
    trace = tmp_path / "trace.bin"
    trace.write_bytes(b"trace")
    table = tmp_path / "table.parquet"
    table.write_bytes(b"one")
    artifact = models.TraceArtifact(format="fake", paths=(trace,))
    before = cache.compute_artifact_digest(artifact, "1.0", [table])
    table.write_bytes(b"two")
    assert cache.compute_artifact_digest(artifact, "1.0", [table]) != before


def test_losing_a_race_returns_the_winners_tables_from_ram(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_calls = 0
    real_read = pl.read_parquet

    def counting_read(*args: object, **kwargs: object) -> pl.DataFrame:
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl, "read_parquet", counting_read)
    store = cache.CacheStore(tmp_path)
    rival = cache.CacheStore(tmp_path)
    with cache.table_session():
        paths = store.get_or_ingest(_artifact(), _RacingAdapter(rival))
        assert paths["demo"].parent == store.entry_dir(_DIGEST)
        assert cache.read_table(paths["demo"])["x"].to_list() == [1, 2]
        assert read_calls == 0
    entry_dir = store.entry_dir(_DIGEST)
    assert sorted(p.name for p in entry_dir.parent.iterdir()) == [_DIGEST]
    assert sorted(p.name for p in entry_dir.iterdir()) == [
        "_meta.json",
        "demo.parquet",
    ]


def test_staged_meta_is_never_counted_as_an_entry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = cache.CacheStore(tmp_path)
    counts: list[int] = []
    real_replace = os.replace

    def recording_replace(src: pathlib.Path, dst: pathlib.Path) -> None:
        counts.append(store.status()["entries"])
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", recording_replace)
    store.get_or_ingest(_artifact(), _WritingAdapter())
    assert counts == [0, 0]
    assert store.status()["entries"] == 1


@pytest.mark.parametrize(
    ("directory", "glob_match"),
    [("run[/v1]", "run"), ("run[1]", "run1"), ("run*", "run_b")],
)
def test_read_table_takes_the_path_literally(
    tmp_path: pathlib.Path, directory: str, glob_match: str
) -> None:
    for name, value in ((directory, 1), (glob_match, 2)):
        (tmp_path / name).mkdir(parents=True)
        pl.DataFrame({"x": [value]}).write_parquet(
            tmp_path / name / "demo.parquet"
        )
    path = tmp_path / directory / "demo.parquet"
    assert cache.read_table(path)["x"].to_list() == [1]
    with cache.table_session():
        assert cache.read_table(path)["x"].to_list() == [1]


class _NewerAdapter(_WritingAdapter):
    version = "1.1"


def _trace(tmp_path: pathlib.Path) -> models.TraceArtifact:
    path = tmp_path / "t.json"
    path.write_text("content")
    return models.TraceArtifact(format="fake", paths=(path,))


def test_log_has_the_rows_of_a_trace_that_is_read_and_reused(
    tmp_path: pathlib.Path,
) -> None:
    store = cache.CacheStore(tmp_path / "cache")
    artifact = _trace(tmp_path)
    with logs.recorded() as records:
        store.get_or_ingest(artifact, _WritingAdapter())
        store.get_or_ingest(artifact, _WritingAdapter())
    main = [r["event"] for r in records if r["level"] == "info"]
    assert main == ["cache.miss", "ingest.read", "cache.hit"]
    ingested = records.data("ingest.read")
    assert (
        ingested["table_rows"]
        == records.data("cache.hit")["table_rows"]
        == {"demo": 2}
    )
    assert ingested["dur_ms"] > 0
    entries = {r["data"]["entry"] for r in records if "entry" in r["data"]}
    key = records.of("cache.key")[0]["data"]
    assert entries == {key["digest"][:8]}
    assert key["adapter_version"] == "1.0"
    assert [(f["name"], f["bytes"]) for f in key["file_details"]] == [
        ("t.json", 7)
    ]
    assert all(r["data"]["format"] == "fake" for r in records)


def test_miss_says_what_has_changed(tmp_path: pathlib.Path) -> None:
    artifact = _trace(tmp_path)
    (path,) = artifact.paths
    two_ranks = models.TraceArtifact(format="fake", paths=(path,), world_size=2)

    def reason(
        trace: models.TraceArtifact, adapter: plugins.TraceAdapter
    ) -> str:
        with logs.recorded() as records:
            cache.CacheStore(tmp_path / "cache").get_or_ingest(trace, adapter)
        return str(records.data("cache.miss")["reason"])

    assert reason(artifact, _WritingAdapter()) == (
        "the cache folder is new or empty"
    )
    other = tmp_path / "other.json"
    other.write_text("content")
    assert reason(
        models.TraceArtifact(format="fake", paths=(other,)), _WritingAdapter()
    ) == ("no entry for these files")
    assert reason(artifact, _NewerAdapter()) == (
        "the adapter's version was 1.0 and is now 1.1"
    )
    assert reason(two_ranks, _NewerAdapter()) == (
        "the world size was 1 and is now 2"
    )
    path.write_text("other content")
    assert reason(two_ranks, _NewerAdapter()) == (
        "the files or their modification times have changed"
    )
    assert reason(artifact, _WritingAdapter()) == (
        "the files or their modification times have changed"
    )
    assert reason(_artifact(), _WritingAdapter()) == "no entry for this digest"


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("no json", "its entry can't be read (JSONDecodeError)"),
        ("[]", "its entry can't be read (TypeError)"),
        ('{"tables": {}}', "its entry has no tables"),
        (
            '{"tables": {"demo": "gone.parquet"}}',
            "its entry lacks the table(s) demo",
        ),
        (
            '{"tables": {"demo": "../../../t.json"}}',
            "its entry lacks the table(s) demo",
        ),
    ],
)
def test_miss_says_why_an_entry_is_not_used(
    tmp_path: pathlib.Path, damage: str, reason: str
) -> None:
    store = cache.CacheStore(tmp_path / "cache")
    artifact = _trace(tmp_path)
    paths = store.get_or_ingest(artifact, _WritingAdapter())
    (paths["demo"].parent / "_meta.json").write_text(damage)
    with logs.recorded() as records:
        store.get_or_ingest(artifact, _WritingAdapter())
    assert records.data("cache.miss")["reason"] == reason


def test_foreign_cache_entries_do_not_stop_a_logged_run(
    tmp_path: pathlib.Path,
) -> None:
    contents = ["", "3", "[]", "{}", '{"format": "fake", "sources": 1}']
    contents += [
        '{"format": [], "sources": []}',
        '{"format": {}, "sources": [1, "a"]}',
    ]
    for index, text in enumerate(contents):
        folder = tmp_path / "cache" / "ab" / str(index)
        folder.mkdir(parents=True)
        (folder / "_meta.json").write_text(text)
    store = cache.CacheStore(tmp_path / "cache")
    with logs.recorded() as records:
        store.get_or_ingest(_trace(tmp_path), _WritingAdapter())
    assert records.data("cache.miss")["reason"] == (
        "the cache folder is new or empty"
    )


def test_failed_ingest_is_logged_with_its_error(tmp_path: pathlib.Path) -> None:
    with (
        logs.recorded() as records,
        pytest.raises(RuntimeError, match="ingest failed"),
    ):
        cache.CacheStore(tmp_path).get_or_ingest(_artifact(), _FailingAdapter())
    assert records.data("ingest.read")["error"] == "RuntimeError"


def test_damaged_table_is_logged_without_a_row_count(
    tmp_path: pathlib.Path,
) -> None:
    store = cache.CacheStore(tmp_path)
    paths = store.get_or_ingest(_artifact(), _WritingAdapter())
    paths["demo"].write_bytes(b"no parquet")
    with logs.recorded() as records:
        assert store.get_or_ingest(_artifact(), _FailingAdapter()) == paths
    assert records.data("cache.hit")["table_rows"] == {"demo": None}


def test_lost_race_is_logged(tmp_path: pathlib.Path) -> None:
    with logs.recorded() as records:
        cache.CacheStore(tmp_path).get_or_ingest(
            _artifact(), _RacingAdapter(cache.CacheStore(tmp_path))
        )
    assert len(records.of("cache.race")) == 1


def test_details_are_not_collected_without_a_log(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> None:
        raise AssertionError("only the log needs this")

    for name in ("_row_counts", "_entries_by_files", "_describe_files"):
        monkeypatch.setattr(cache, name, fail)
    store = cache.CacheStore(tmp_path / "cache")
    for _ in range(2):
        store.get_or_ingest(_trace(tmp_path), _WritingAdapter())


def test_table_read_from_disk_is_logged_once(tmp_path: pathlib.Path) -> None:
    paths = cache.CacheStore(tmp_path).get_or_ingest(
        _artifact(), _WritingAdapter()
    )
    with logs.recorded() as records, cache.table_session():
        cache.read_table(paths["demo"])
        cache.read_table(paths["demo"])
    table = records.data("table.read")
    assert (table["entry"], table["rows"]) == (_DIGEST[:8], 2)


def test_clearing_the_cache_is_logged(tmp_path: pathlib.Path) -> None:
    store = cache.CacheStore(tmp_path / "cache")
    store.get_or_ingest(_artifact(), _WritingAdapter())
    with logs.recorded() as records:
        store.clear()
    assert records.data("cache.clear")["entries"] == 1


def test_preset_digest_needs_no_referenced_files(
    tmp_path: pathlib.Path,
) -> None:
    class _Adapter(_WritingAdapter):
        def referenced_paths(self, artifact: models.TraceArtifact) -> None:
            raise FileNotFoundError("the files behind the entry are gone")

    with logs.recorded():
        paths = cache.CacheStore(tmp_path).get_or_ingest(
            _artifact(), _Adapter()
        )
    assert list(paths) == ["demo"]


class _NotingAdapter(_WritingAdapter):
    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        cache.note("fake.guess", "%d of %s", 2, "a\nb", names=["x"], exc_info=1)
        cache.debug_note("fake.detail", "50% done", path=pathlib.Path.home())
        cache.note("fake.broken", "%d steps", "three", value=float("nan"))
        cache.note("fake.\ud800", "%s", "\udcff", value=2**80)
        return super().ingest(artifact, out_dir)


_ADAPTER_LOGGER = f"cta.ext.{__name__}"


def _notes(records: logs.Records) -> list[tuple[str, str, str]]:
    return [
        (record["event"], record["level"], record["msg"])
        for record in records
        if record["logger"] == _ADAPTER_LOGGER
    ]


def test_notes_are_saved_without_a_log_and_repeated_from_the_cache(
    tmp_path: pathlib.Path,
) -> None:
    cache.CacheStore(tmp_path / "quiet").get_or_ingest(
        _artifact(), _NotingAdapter()
    )
    with logs.recorded() as first:
        cache.CacheStore(tmp_path / "logged").get_or_ingest(
            _artifact(), _NotingAdapter()
        )
    for folder in ("quiet", "logged"):
        with logs.recorded() as later:
            cache.CacheStore(tmp_path / folder).get_or_ingest(
                _artifact(), _NotingAdapter()
            )
        assert _notes(later) == _notes(first)
        for event in ("fake.guess", "fake.detail", "fake.broken"):
            assert later.data(event)["from_cache"] is True
            assert "from_cache" not in first.data(event)
    assert _notes(first) == [
        ("fake.guess", "info", "2 of a\nb"),
        ("fake.detail", "debug", "50% done"),
        ("fake.broken", "info", "%d steps (the arguments do not fit)"),
        ("fake.\\ud800", "info", "\\udcff"),
    ]
    assert later.data("fake.detail")["path"] == "~"
    assert later.data("fake.guess")["names"] == ["x"]


def _replace_notes(root: pathlib.Path, notes: object) -> None:
    (meta_path,) = root.glob("*/*/_meta.json")
    meta = json.loads(meta_path.read_text())
    meta["notes"] = notes
    meta_path.write_text(json.dumps(meta))


@pytest.mark.parametrize(
    "notes",
    [
        None,
        "text",
        {"event": "a"},
        [None, 1, "a", [], {}],
        [{"event": 1, "msg": "m", "data": {}}],
        [{"event": "e", "msg": None, "data": {}}],
        [{"event": "e", "msg": "m", "data": ["x"]}],
    ],
)
def test_entry_with_malformed_notes_is_still_used(
    tmp_path: pathlib.Path, notes: object
) -> None:
    store = cache.CacheStore(tmp_path)
    store.get_or_ingest(_artifact(), _NotingAdapter())
    _replace_notes(tmp_path, notes)
    with logs.recorded() as records:
        tables = store.get_or_ingest(_artifact(), _NotingAdapter())
    assert list(tables) == ["demo"]
    assert records.of("cache.hit")
    assert _notes(records) == []


def test_notes_from_someone_elses_cache_stay_harmless(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = cache.CacheStore(tmp_path)
    store.get_or_ingest(_artifact(), _NotingAdapter())
    forged = {
        "event": "x",
        "msg": "%s %d\n\x1b[31mERROR",
        "level": "error",
        "data": {"event": "y", "msg": 1, "exc_info": True, "a": "b" * 9000},
    }
    _replace_notes(
        tmp_path, [forged | {"detail": flag} for flag in (False, "no", None)]
    )
    with log.configure("debug"):
        store.get_or_ingest(_artifact(), _NotingAdapter())
    lines = [
        line
        for line in capsys.readouterr().err.splitlines()
        if "ERROR" in line or "bbb" in line
    ]
    levels = [line.split()[1] for line in lines]
    assert levels == ["INFO", "DEBUG", "DEBUG"]
    for line in lines:
        assert "\x1b" not in line
        assert r"%s %d\n\x1b[31mERROR" in line
        assert len(line) < 2500

    context = {"group": "a", "trial": 0, "format": "fake"}
    forged["data"] = {**dict.fromkeys(context, "x"), "exc_info": True, "n": 1}
    _replace_notes(tmp_path, [forged | {"detail": False}])
    with logs.recorded() as records, log.fields(group="a", trial=0):
        try:
            raise ValueError
        except ValueError:
            store.get_or_ingest(_artifact(), _NotingAdapter())
    (record,) = records.of("x")
    assert record["data"] == {**context, "n": 1, "from_cache": True}
    assert "exc" not in record

    _replace_notes(tmp_path, [forged | {"detail": False}] * 5000)
    with logs.recorded() as records:
        store.get_or_ingest(_artifact(), _NotingAdapter())
    assert len(records.of("x")) == 200


def test_notes_that_repeat_for_many_files_are_counted(
    tmp_path: pathlib.Path,
) -> None:
    class _ManyFiles(_WritingAdapter):
        def ingest(
            self, artifact: models.TraceArtifact, out_dir: pathlib.Path
        ) -> dict[str, pathlib.Path]:
            for index in range(300):
                cache.note("fake.file", "file %d", index)
                cache.debug_note("fake.detail", "file %d", index)
                cache.debug_note(f"fake.{index}", "file %d", index)
            return super().ingest(artifact, out_dir)

    runs = []
    for _ in range(2):
        with logs.recorded() as records:
            cache.CacheStore(tmp_path).get_or_ingest(_artifact(), _ManyFiles())
        runs.append(_notes(records))
    assert runs[0] == runs[1]
    assert len(runs[0]) == 200
    assert [note for note in runs[0] if note[1] == "info"] == [
        ("fake.file", "info", "file 0"),
        ("fake.file", "info", "file 1"),
        ("fake.file", "info", "file 2"),
        ("notes.left_out", "info", "701 more notes of these kinds"),
    ]
    events = records.data("notes.left_out")["count_by_event"]
    assert events["fake.file"] == 297


def test_note_outside_the_cache_is_only_logged(tmp_path: pathlib.Path) -> None:
    with logs.recorded() as records:
        _NotingAdapter().ingest(_artifact(), tmp_path)
        with cache.notes_of(_NotingAdapter()) as saved:
            cache.note("fake.inside", "text")
    loggers = [r["logger"] for r in records if r["event"].startswith("fake")]
    assert loggers == ["cta.adapters"] * 4 + [_ADAPTER_LOGGER]
    assert [note["event"] for note in saved] == ["fake.inside"]


def test_entry_that_another_process_writes_first_is_used(
    tmp_path: pathlib.Path,
) -> None:
    class _SlowAdapter(_NotingAdapter):
        def ingest(
            self, artifact: models.TraceArtifact, out_dir: pathlib.Path
        ) -> dict[str, pathlib.Path]:
            cache.CacheStore(tmp_path).get_or_ingest(
                artifact, _WritingAdapter()
            )
            return super().ingest(artifact, out_dir)

    with logs.recorded() as records:
        tables = cache.CacheStore(tmp_path).get_or_ingest(
            _artifact(), _SlowAdapter()
        )
    assert records.of("cache.race")
    assert tables["demo"].is_file()
    (meta_path,) = tmp_path.glob("*/*/_meta.json")
    assert json.loads(meta_path.read_text())["notes"] == []
