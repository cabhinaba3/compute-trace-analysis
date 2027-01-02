# Adding your own formats, comparisons and plots

Trace formats, profilers, comparisons (aspects), plots and export formats are plugins. The built-in ones register in the same way as yours:

| To add | Decorate with |
| --- | --- |
| a trace format | `cta.register_adapter` |
| a profiler | `cta.register_profiler` |
| a comparison | `cta.register_aspect` |
| a plot | `cta.register_plot` |
| an export format | `cta.register_writer` |

Then tell CTA where your module is, in your package's `pyproject.toml`:

```toml
[project.entry-points."cta.plugins"]
my_format = "my_package.cta_format"
```

CTA imports your module the first time it looks something up.

A profiler can list the names of its options in a class attribute, `option_names = ("trace", "sample")`. `cta profile` then warns about an `--opt` that is not in the list.

The interfaces are documented in [`src/cta/plugins.py`](../src/cta/plugins.py). [`src/cta/table_schemas.py`](../src/cta/table_schemas.py) has the tables that several formats share.

## Logging

Log what your plugin decides with `cta.log`, so that a user can see why a result looks the way it does:

```python
from cta import log

_log = log.get_logger(__name__)

def read_events(path):
    with _log.span("my_format.read", "reading %s", path.name) as span:
        rows, skipped = parse(path)
        span.set(rows=len(rows), skipped=skipped)
    if not rows:
        _log.warning("my_format.empty", "%s has no events", path.name)
    return rows
```

The first argument is the name of the event. Keep it the same when you reword the message, because tests and scripts match on it. `debug`, `info` and `warning` log one record. `span` and `debug_span` also log how long their block took.

- `_log.warning` is only printed with `-v`. To always warn about a trace, call `cta.ingest.cache.warn` with a text that names the file. CTA repeats it when the tables come from the cache.
- In an adapter, log what you guessed or left out with `cta.ingest.cache.note("my_format.steps_guessed", "no step markers, so %d ranges are the steps", count)`. It is logged like `_log.info`, saved with the cached tables, and logged again when they come from the cache. `cache.debug_note` does the same for details. Call both from the thread that runs `ingest`. Of each event, CTA logs the first 3 notes per trace (20 for details) and counts the rest.
- CTA repeats only `cache.warn` and the notes. What `ingest` logs with `_log` or `log.warn` is missing when the tables come from the cache.
- For any other warning, call `log.warn("my_format.clamped", "%d negative durations became 0", count)`. It raises a `cta.log.CtaWarning`, which `cta` prints as one line, and writes it to the log if a session is open.
- Give a field the same type and unit wherever you use its name, so that a log can be loaded as one table. In CTA's own records, `rows` and `files` are always numbers, and a time in milliseconds ends in `_ms`.
- Log once per file or table, with counts. A call for every event slows a trace down.
- Pass names from a trace as arguments or fields, never inside the message text.
- The `start` method of a profiler can log. What `stop` logs is lost when `cta profile` runs the profiler inside the user's program, so log that in `convert`.
- Don't log command lines, environment variables or host names. People attach logs to public issues.
- Don't `yield` inside a span or `log.fields`. The records of the caller would get the wrong span or fields.
- CTA adds `group`, `trial` and `format` to what an adapter logs during an analysis, and `aspect` to what an aspect logs.
- In a thread pool, submit jobs with `contextvars.copy_context().run` to keep the fields of `log.fields`.

A plugin module `my_package.my_format` logs as `cta.ext.my_package.my_format`. Its records are part of what `-v` shows, and `--log-level off,ext.my_package=debug` shows only yours. In a notebook:

```python
with log.configure("info,ext.my_package=debug", file="run.jsonl"):
    cta.analyze("trace.my")
```

This prints them on stderr and appends all of them to `run.jsonl`, one JSON object per line. The file can contain paths and names from your traces. An application that sets up `logging` itself gets the records from the `cta` logger without a session. It gets CTA's warnings through `logging.captureWarnings(True)`.
