"""Export formats that draw static Matplotlib plots: ``pdf``, ``svg``, ``png``.

The static formats draw every plot kind marked ``exported`` that applies to
the report.
"""

from __future__ import annotations

import functools
import pathlib

from cta import _optional
from cta import log
from cta import models
from cta.export import writers
from cta.viz import registry

_log = log.get_logger(__name__)


def _write_figures(
    report: models.Report, out_dir: pathlib.Path, extension: str
) -> dict[str, pathlib.Path]:
    """Writes one ``<kind>.<extension>`` per exported kind that applies."""
    _optional.require("matplotlib", extra="viz", purpose="exporting figures")
    written: dict[str, pathlib.Path] = {}
    skipped: list[str] = []
    for kind in registry.exported_kinds():
        figure_path = out_dir / f"{kind}.{extension}"
        try:
            report.plot(kind, path=figure_path)
        except registry.NotApplicableError as exc:
            _log.debug(
                "plot.skipped",
                "the plot does not apply",
                kind=kind,
                reason=str(exc),
            )
            skipped.append(kind)
            continue
        except ValueError as exc:
            _log.warning(
                "plot.failed",
                "a plot could not be drawn and is left out",
                kind=kind,
                reason=str(exc),
            )
            _log.debug("plot.error", "the plot failed", exc_info=exc, kind=kind)
            skipped.append(kind)
            continue
        written[f"{extension}:{kind}"] = figure_path
    _log.info(
        "plot.done",
        "%d plot(s) drawn, %d skipped",
        len(written),
        len(skipped),
        file_format=extension,
        skipped=skipped,
    )
    return written


for _extension in ("pdf", "svg", "png"):
    writers.WRITERS.register(
        _extension,
        functools.partial(_write_figures, extension=_extension),
        module=__name__,
    )
