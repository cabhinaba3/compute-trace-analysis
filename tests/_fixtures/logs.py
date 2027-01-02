"""Reads back what CTA logs inside a block."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import functools
import json
import pathlib
import re
import tempfile
from typing import Any

import cta
from cta import log

_KINDS = {bool: "bool", int: "number", float: "number", str: "text"}
_first_use: dict[str, tuple[str, str]] = {}


class Records(list[dict[str, Any]]):
    """The records of a log file, in order."""

    def of(self, event: str) -> list[dict[str, Any]]:
        """Returns the records of one event."""
        return [record for record in self if record["event"] == event]

    def data(self, event: str) -> dict[str, Any]:
        """Returns the fields of the only record of an event."""
        (record,) = self.of(event)
        fields: dict[str, Any] = record["data"]
        return fields


@functools.cache
def _events_of_cta() -> frozenset[str]:
    """Returns the event names in CTA's source; tests log others."""
    package = pathlib.Path(cta.__file__).parent
    return frozenset(
        name
        for path in package.rglob("*.py")
        for name in re.findall(r'"([a-z_]+\.[a-z_]+)"', path.read_text())
    )


def _kind(value: object) -> str:
    if isinstance(value, list):
        return f"list of {_kind(value[0])}"
    return _KINDS.get(type(value), "object")


def check_field_types(records: Records) -> None:
    """Fails if a field has another type than in an earlier record.

    Scripts load a log as one table, with a column for each field.

    Args:
        records: The records, which are compared with all that this process
            has checked before.

    Raises:
        AssertionError: The type differs.
    """
    for record in records:
        event = record["event"].removesuffix(".start")
        if event not in _events_of_cta():
            continue
        for name, value in record["data"].items():
            if value is None or value == []:
                continue
            kind, first = _first_use.setdefault(name, (_kind(value), event))
            assert _kind(value) == kind, (
                f"'{name}' is a {_kind(value)} in {event}, a {kind} in {first}"
            )


def read(path: pathlib.Path) -> Records:
    """Returns the records in a log file, after a check of their types."""
    lines = path.read_text(encoding="utf-8").splitlines()
    records = Records(json.loads(line) for line in lines)
    check_field_types(records)
    return records


@contextlib.contextmanager
def recorded() -> Iterator[Records]:
    """Yields a list that holds the block's records once it has ended."""
    records = Records()
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "log.jsonl"
        try:
            with log.configure("off", file=path):
                yield records
        finally:
            records.extend(read(path))
