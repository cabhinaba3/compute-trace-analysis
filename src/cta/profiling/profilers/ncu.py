"""NVIDIA Nsight Compute (``ncu``) wrapper profiler."""

from __future__ import annotations

from collections.abc import Sequence

from cta import plugins
from cta.profiling import base


@plugins.register_profiler("ncu")
class NcuProfiler:
    """Wraps ``ncu`` and converts its report/CSV via ``NcuAdapter``.

    Options (``--opt key=value``):
        set: Nsight Compute metric set (default ``"full"``).
        csv: If ``True``, emit raw CSV in base units instead of
            ``.ncu-rep``.
        kernel_name: Optional regex passed to ``--kernel-name``.
        launch_skip: Optional integer passed to ``--launch-skip``.
        launch_count: Optional integer passed to ``--launch-count``.
        executable: Explicit path to the ``ncu`` binary.
    """

    name = "ncu"
    version = "1.0"
    modes = ("subprocess",)
    option_names = (
        "set",
        "csv",
        "kernel_name",
        "launch_skip",
        "launch_count",
        "executable",
    )
    description = "NVIDIA Nsight Compute kernel profiler (ncu)"

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Builds the ``ncu`` command wrapping ``command``."""
        ncu_exe = base.find_tool("ncu", "ncu", ctx.options, "NCU_PATH")
        metric_set = str(ctx.options.get("set", "full"))
        cmd = [ncu_exe, "--set", metric_set]
        if ctx.options.get("csv"):
            csv_path = ctx.raw_dir / "report.csv"
            # Base units: otherwise ncu writes times and sizes as us, Mbyte
            # and so on, and the reader depends on knowing each prefix.
            cmd.extend(
                [
                    "--csv",
                    "--page",
                    "raw",
                    "--print-units",
                    "base",
                    "--log-file",
                    str(csv_path),
                ]
            )
        else:
            out_prefix = ctx.raw_dir / "report"
            cmd.extend(["--force-overwrite", "-o", str(out_prefix)])
        kernel_name = ctx.options.get("kernel_name")
        if kernel_name is not None:
            cmd.extend(["--kernel-name", str(kernel_name)])
        launch_skip = ctx.options.get("launch_skip")
        if launch_skip is not None:
            cmd.extend(["--launch-skip", str(launch_skip)])
        launch_count = ctx.options.get("launch_count")
        if launch_count is not None:
            cmd.extend(["--launch-count", str(launch_count)])
        cmd.extend(ctx.profiler_args)
        cmd.extend(command)
        return cmd

    def convert(self, ctx: base.ProfilerContext) -> dict[str, base.TableOutput]:
        """Converts captured ``.ncu-rep`` / ``.csv`` files via CTA."""
        reports = sorted(
            [
                *ctx.raw_dir.rglob("*.ncu-rep"),
                *ctx.raw_dir.rglob("*.ncu-repz"),
            ]
        )
        csvs = sorted(ctx.raw_dir.rglob("*.csv"))
        selected = reports or csvs
        if not selected:
            raise FileNotFoundError(
                f"ncu produced no .ncu-rep or .csv files in {ctx.raw_dir}"
            )
        return dict(base.ingest_with_adapter("ncu", selected, ctx.tables_dir))
