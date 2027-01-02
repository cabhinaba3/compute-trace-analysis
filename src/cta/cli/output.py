"""Console handles and report output shared by the CLI commands."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import logging
import os
import pathlib
from typing import TYPE_CHECKING
import warnings

from rich import console as rich_console
from rich import markup as rich_markup
import typer

from cta import log

if TYPE_CHECKING:
    from cta import models


# The logger of log.warn; -v does not print its records.
_warnings_logger = log.get_logger("cta.warnings")
_SHOWN = "warning.shown"

COMMAND_ERRORS = (
    ValueError,
    FileNotFoundError,
    FileExistsError,
    IsADirectoryError,
    NotADirectoryError,
    PermissionError,
    RuntimeError,
    ImportError,
)


console = rich_console.Console()


err_console = rich_console.Console(stderr=True)


def print_error(message: object) -> None:
    """Prints an error on stderr.

    The text is printed as given: Rich would otherwise read a bracket such as
    the ``[sql]`` in an install hint as a style tag and drop it.

    Args:
        message: The error text or exception.
    """
    err_console.print(
        f"[bold red]error:[/bold red] {rich_markup.escape(str(message))}"
    )


def print_warning(event: str, message: object) -> None:
    """Prints a warning on one line of stderr and records it in the log.

    Args:
        event: Name of the event in the log.
        message: The warning text, printed as given like that of an error.
    """
    err_console.print(
        f"[yellow]warning:[/yellow] {rich_markup.escape(str(message))}",
        soft_wrap=True,
    )
    _warnings_logger.warning(event, "%s", message)


@contextlib.contextmanager
def warnings_as_lines(*, log_text: bool = True) -> Iterator[None]:
    """Prints CTA's warnings as one line each and logs those of others.

    Python normally adds the source line that warned, which says nothing
    about the trace. Warnings from other packages keep that form. Python still
    decides which warnings are printed.

    Args:
        log_text: Whether the log gets the text and fields of a warning, or
            only its event name.

    Yields:
        Nothing.
    """
    outer = warnings.formatwarning

    def format_warning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        line: str | None = None,
    ) -> str:
        if issubclass(category, log.CtaWarning):
            return f"warning: {message}\n"
        _warnings_logger.warning(
            _SHOWN,
            "%s",
            message,
            category=category.__name__,
            origin=f"{os.path.basename(filename)}:{lineno}",
        )
        return outer(message, category, filename, lineno, line)

    warnings.formatwarning = format_warning
    if not log_text:
        _warnings_logger.std.addFilter(_remove_text)
    try:
        yield
    finally:
        warnings.formatwarning = outer
        if not log_text:
            _warnings_logger.std.removeFilter(_remove_text)


def _remove_text(record: logging.LogRecord) -> bool:
    values = vars(record)
    fields = values["cta_fields"]
    # The fields of this event are the class and the place of the warning.
    if values.get("cta_event") != _SHOWN:
        fields = {name: fields[name] for name in ("rank",) if name in fields}
    values.update(msg="the text is not logged", args=(), cta_fields=fields)
    return True


FORMAT_HELP = (
    "Stdout format: 'rich' (tables) or 'json' (machine-readable, for piping "
    "to jq)."
)


def split_comma_separated(value: str | None) -> list[str] | None:
    """Splits a comma-separated option value into its non-empty items.

    Args:
        value: The raw option value, for example ``"a, b,,c"``.

    Returns:
        The stripped, non-empty items, or ``None`` when ``value`` is ``None``
        or empty.
    """
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def split_comma_separated_ints(value: str | None) -> list[int]:
    """Parses a comma-separated option value such as ``"0,1"`` into ints."""
    return [int(item) for item in split_comma_separated(value) or []]


def check_output_format(output_format: str) -> None:
    """Rejects an unknown stdout format before analysis runs."""
    if output_format not in ("rich", "json"):
        raise typer.BadParameter(
            f"Unknown --format '{output_format}' (expected 'rich' or 'json')."
        )


def check_export_formats(out_dir: pathlib.Path | None, export: str) -> None:
    """Exits with an error if ``--export`` names an unknown format.

    Called before the analysis, so a typo does not cost a full run.

    Args:
        out_dir: The ``--out-dir`` value; nothing is checked without one.
        export: The ``--export`` value, comma-separated.

    Raises:
        typer.Exit: A format is unknown (exit code 2).
    """
    if out_dir is None:
        return
    from cta.export import writers

    try:
        writers.resolve_formats(split_comma_separated(export) or [])
    except ValueError as exc:
        print_error(exc)
        raise typer.Exit(code=2) from exc


def emit_report(
    report: models.Report,
    output_format: str,
    out_dir: pathlib.Path | None,
    export: str,
) -> None:
    """Prints a report to stdout and optionally exports it to files.

    In ``json`` mode stdout carries only the JSON document, so the export
    status lines go to stderr.

    Args:
        report: The report to print and export.
        output_format: Stdout format, ``"rich"`` (tables) or ``"json"``.
        out_dir: Export directory; ``None`` skips the export.
        export: Comma-separated export formats.

    Raises:
        typer.BadParameter: If ``output_format`` is neither ``"rich"`` nor
            ``"json"``.
    """
    from cta.export import serialize
    from cta.export import terminal

    check_output_format(output_format)
    status_console = err_console if output_format == "json" else console
    if output_format == "json":
        typer.echo(serialize.report_to_json(report))
    else:
        terminal.render_terminal_report(report, console=console)
    if out_dir is not None:
        paths_by_format = report.export(
            out_dir, formats=split_comma_separated(export) or []
        )
        for export_format, export_path in paths_by_format.items():
            status_console.print(
                f"[green]✓ Exported {export_format}:[/green] "
                f"{rich_markup.escape(str(export_path))}"
            )
