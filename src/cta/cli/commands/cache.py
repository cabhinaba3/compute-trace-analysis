"""The ``cache`` command group: inspect and clear the trace cache."""

from __future__ import annotations

import pathlib
from typing import Annotated

import typer

from cta.cli import options
from cta.cli import output

cache_app = typer.Typer(
    help="Manage the content-addressed Parquet trace cache."
)


@cache_app.callback()
def _group(
    ctx: typer.Context,
    verbose: options.Verbose = 0,
    log_level: options.LogLevel = None,
    log_file: options.LogFile = None,
) -> None:
    """Declares the options that ``cta cache`` takes before a command."""
    options.collect(ctx, verbose, log_level, log_file)


# The two commands below have no docstring on purpose: Typer would show it as
# their --help text, which is currently empty.


def cache_status(
    cache_dir: Annotated[
        pathlib.Path, typer.Option("--cache-dir")
    ] = pathlib.Path(".cta_cache"),
) -> None:
    """Shows how many trace entries the cache holds and how large it is."""
    from cta.ingest import cache

    status = cache.CacheStore(cache_dir).status()
    output.console.print(
        f"Cache entries: [bold]{status['entries']}[/bold], "
        f"Size: [bold]{status['bytes'] / 1e6:.2f} MB[/bold]"
    )


def cache_clear(
    cache_dir: Annotated[
        pathlib.Path, typer.Option("--cache-dir")
    ] = pathlib.Path(".cta_cache"),
) -> None:
    """Deletes every cached trace entry."""
    from cta.ingest import cache

    removed = cache.CacheStore(cache_dir).clear()
    output.console.print(
        f"Cleared [bold]{removed}[/bold] cached trace entries."
    )


def register(app: typer.Typer) -> None:
    """Adds the ``cta cache`` command group to the application."""
    cache_app.command("status")(options.logged(cache_status))
    cache_app.command("clear")(options.logged(cache_clear))
    app.add_typer(cache_app, name="cache")
