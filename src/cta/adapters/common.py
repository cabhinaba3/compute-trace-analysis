"""File helpers shared by the trace adapters.

Sniffing the start of a (possibly gzip-compressed) file, writing an adapter's
tables as Parquet, decoding flat UTF-8 string buffers through Arrow, and
reading the rank out of a per-rank file name.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence, Set
import gzip
import itertools
import pathlib
import re
import zlib

import numpy as np
import polars as pl

from cta.adapters import _arrow
from cta.ingest import cache

# A rank needs an explicit ``rank``/``.r`` prefix. A bare ``.<digits>`` is
# often a timestamp (``worker0.<ns>.pt.trace.json``) or a version
# (``llama3.1.nsys-rep``), so it only counts in Chakra's ``<name>.<rank>.et``,
# and only up to 5 digits there, so a date such as ``trace.20250101.et`` does
# not become a world size of 20 million.
_RANK_RE = re.compile(r"(?:rank[_.-]?|\.r)(\d+)(?:\.[^.]+)+$", re.IGNORECASE)
_ET_RANK_RE = re.compile(r"\.(\d{1,5})\.et$", re.IGNORECASE)
# Ranks are stored as Int32.
_MAX_RANK = 2**31 - 1
_DIGITS_RE = re.compile(r"(\d+)")


def peek_text(path: pathlib.Path, max_bytes: int = 8192) -> str:
    """Returns the first decompressed text bytes of a file, or '' on error."""
    try:
        if path.suffix.lower() == ".gz":
            with gzip.open(path, "rb") as gz:
                return gz.read(max_bytes).decode("utf-8", errors="ignore")
        with path.open("rb") as fh:
            return fh.read(max_bytes).decode("utf-8", errors="ignore")
    except (OSError, EOFError, zlib.error):
        return ""


def write_tables(
    out_dir: pathlib.Path, tables: dict[str, pl.DataFrame]
) -> dict[str, pathlib.Path]:
    """Writes tables as LZ4 Parquet files and caches them in session RAM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table_paths: dict[str, pathlib.Path] = {}
    for table_name, table in tables.items():
        table_path = out_dir / f"{table_name}.parquet"
        table.write_parquet(table_path, compression="lz4")
        cache.put_table(table_path, table)
        table_paths[table_name] = table_path
    return table_paths


def infer_rank(path: pathlib.Path, fallback: int) -> int:
    """Returns the rank encoded in a per-rank trace file name.

    Recognises names such as ``..._rank3.sqlite``, ``trace.rank3.et``,
    ``trace.r3.json`` and Chakra's ``trace.3.et``. Other dot-separated digits,
    such as the timestamp in PyTorch Profiler's
    ``<worker>.<timestamp_ns>.pt.trace.json`` or the version in
    ``llama3.1.nsys-rep``, are not ranks.

    Args:
        path: The trace file.
        fallback: Rank to return when the name encodes none, or encodes one
            too large for the Int32 rank columns.

    Returns:
        The encoded rank, else ``fallback``.
    """
    return rank_and_source(path, fallback)[0]


def rank_and_source(path: pathlib.Path, fallback: int) -> tuple[int, str]:
    """Returns what ``infer_rank`` returns, and where the rank comes from.

    Args:
        path: The trace file.
        fallback: The file's place among the files of the artifact.

    Returns:
        The rank, and ``"name"`` or ``"position"``.
    """
    match = _RANK_RE.search(path.name) or _ET_RANK_RE.search(path.name)
    if match is not None and int(match.group(1)) <= _MAX_RANK:
        return int(match.group(1)), "name"
    return fallback, "position"


def note_ranks(
    placed: Sequence[tuple[pathlib.Path, int, str]],
    sizes: Iterable[int] | None = None,
    steps: Iterable[Set[int]] | None = None,
) -> set[int]:
    """Notes which rank each file got, and what looks wrong about it.

    Warns about files with the same rank, see ``warn_shared_ranks``.

    Args:
        placed: Each trace file, its first rank, and whether that comes from
            the ``"trace"``, the file's ``"name"`` or its ``"position"``. A
            file that was given twice is in the list twice.
        sizes: The number of ranks in each file, if that can be more than one.
        steps: The step numbers in each file, if the format has them.

    Returns:
        The ranks of all files.
    """
    held = [
        (path.name, set(range(rank, rank + size)))
        for (path, rank, _), size in zip(
            placed, sizes or itertools.repeat(1), strict=False
        )
    ]
    numbers = set[int]().union(*(own for _, own in held))
    cache.debug_note(
        "ranks.assigned",
        "%d rank(s) in %d file(s)",
        len(numbers),
        len(placed),
        file_ranks=[
            {"name": name, "ranks": sorted(own), "source": source}
            for (name, own), (*_, source) in zip(held, placed, strict=True)
        ],
    )
    if len(placed) < 2:
        return numbers
    guessed = sum(source == "position" for *_, source in placed)
    if guessed:
        cache.note(
            "ranks.guessed",
            "%d of %d files don't say their rank, so it follows from their "
            "place in the list of files",
            guessed,
            len(placed),
        )
    note_missing_ranks(numbers)
    warn_shared_ranks(
        (name, own, numbers_of_steps)
        for (name, own), numbers_of_steps in zip(
            held, steps or itertools.repeat(frozenset[int]()), strict=False
        )
    )
    return numbers


def note_missing_ranks(ranks: Set[int]) -> None:
    """Notes the gaps in the rank numbers, which are files left out.

    Args:
        ranks: The ranks that were read.
    """
    missing = max(ranks, default=-1) + 1 - len(ranks)
    if missing > 0:
        gaps = (rank for rank in itertools.count() if rank not in ranks)
        cache.note(
            "ranks.missing",
            "nothing for %d of the ranks up to %d",
            missing,
            max(ranks),
            ranks=list(itertools.islice(gaps, min(missing, 100))),
        )


def warn_shared_ranks(
    files: Iterable[tuple[str, Set[int], Set[int]]],
) -> bool:
    """Warns about files with the same rank: often two runs in one folder.

    Files of one rank with different steps are parts of one run, such as those
    of a PyTorch schedule that repeats, and give no warning.

    Args:
        files: The name of each file, its ranks and its step numbers, which
            are empty if they are unknown.

    Returns:
        Whether there was something to warn about.
    """
    seen: dict[int, tuple[str, set[int]]] = {}
    shared: dict[int, str] = {}
    for name, ranks, steps in files:
        for rank in ranks:
            if rank not in seen:
                seen[rank] = name, set(steps)
                continue
            first, earlier = seen[rank]
            if not steps or not earlier or steps & earlier:
                shared.setdefault(rank, first)
            earlier |= steps
    if shared:
        rank = min(shared)
        cache.warn(
            f"{shared[rank]}: {len(shared)} rank(s) have more than one file, "
            f"such as rank {rank}; the files of a rank are read as one run, "
            "so give separate runs as separate inputs."
        )
    return bool(shared)


def note_gpu_work(
    kernels: pl.DataFrame,
    steps: pl.DataFrame,
    ranks: Iterable[int],
    unlaunched: int,
) -> None:
    """Notes the GPU work that is missing or hard to assign to a step.

    Args:
        kernels: The ``kernels`` table of all ranks.
        steps: The ``steps`` table of all ranks.
        ranks: The ranks that were read.
        unlaunched: The number of kernels and copies without a launch time.
    """
    cache.debug_note(
        "steps.found",
        "%d step range(s)",
        steps.height,
        different_numbers=steps["step"].n_unique(),
        rank_count=steps["rank"].n_unique(),
    )
    if unlaunched:
        cache.note(
            "steps.no_launch",
            "%d kernels and copies have no launch time, so they get the step "
            "in which they started",
            unlaunched,
        )
    outside = int((kernels["step"] < 0).sum())
    if outside:
        cache.note(
            "steps.outside",
            "%d of %d kernels and copies were launched outside every step",
            outside,
            kernels.height,
        )
    idle = sorted(set(ranks) - set(kernels["rank"].unique().to_list()))
    if idle:
        cache.note(
            "ranks.without_gpu_work",
            "%d rank(s) have no kernels or copies",
            len(idle),
            ranks=idle,
        )


def sort_paths(paths: Iterable[pathlib.Path]) -> list[pathlib.Path]:
    """Sorts paths with the numbers in them compared by value.

    A file whose name encodes no rank gets its position in this order, so
    ``ddp.10.sqlite`` must come after ``ddp.9.sqlite``, not after
    ``ddp.1.sqlite``.

    Args:
        paths: The paths to sort.

    Returns:
        The paths in order; equal numbers fall back to the plain path string.
    """

    def key(path: pathlib.Path) -> tuple[list[str | int], str]:
        text = str(path)
        # re.split with a group alternates text and digit runs, starting with
        # text, so equal positions always hold the same type.
        parts: list[str | int] = [
            int(part) if index % 2 else part
            for index, part in enumerate(_DIGITS_RE.split(text))
        ]
        return parts, text

    return sorted(paths, key=key)


def fallback_positions(
    paths: Iterable[pathlib.Path],
) -> dict[pathlib.Path, int]:
    """Returns each path's position in ``sort_paths`` order.

    Readers pass it to ``infer_rank`` as the rank of a file whose name
    encodes none, and still read the files in plain sorted order, so their
    tables keep the same row order.

    Args:
        paths: The files of one artifact.

    Returns:
        Each path mapped to its position.
    """
    return {path: index for index, path in enumerate(sort_paths(paths))}


def strings_from_ends(ends: np.ndarray, byte_buf: np.ndarray) -> pl.Series:
    """Decodes flat UTF-8 string bytes with end offsets into a Polars Series."""
    if len(ends) == 0:
        return pl.Series([], dtype=pl.String)
    return pl.Series(_arrow.large_string_from_ends(ends, byte_buf))
