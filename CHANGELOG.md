# Changelog

## Unreleased

- `cta analyze` and `cta compare` crashed with a Polars error when a run in the CPU report had the label `module`. That is now an error that asks for another label, as for other labels that name a result column (#167).

## 0.3.0 - 2027-01-02

Every command can now show or log what it did with your traces, with `-v` and `--log-file`. Mistakes in options and manifests that CTA used to ignore now give a warning or an error, so a manifest that worked with 0.2 can be refused.

- A mistyped `--opt`, such as `--opt tracee=cuda`, was ignored without a word, so a long capture ran with the wrong settings. CTA now warns before the run and lists the options of the profiler. This also applies to `--sidecar-opt`, `cta.profile` and `cta.profile_command`. A profiler plugin can list its options in `option_names`; without a list it is not checked (#176).

- When a profiler in `with cta.profile(..., keep_raw=True)` failed to stop and the folder already held a `raw` folder, the raw files were saved twice, in two `failed_` folders. They are now saved once (#176).

- When `cta compare` got `--gate` more than once, only the last one counted, so a regression that an earlier gate should have caught passed with exit code 0. Every `--gate` now counts, and each can still hold several gates separated by commas. Two different limits for the same metric, also in one list, are now an error. Before, the last one won (#176).

- `--ranks 7` on a trace with four ranks gave a table of zeros without a word. CTA now warns about each rank or device you ask for that a trace has no data for, and says which ones it has. It also warns when a device exists but not on the ranks you chose. The exit code stays the same (#176).

- When several files of one run had the same rank, for example because a folder held two runs, CTA added them up as one run without a word. It now warns and names the first file and rank, unless the step numbers in the files differ, as in the files of a PyTorch `schedule` with `repeat`. This applies to Kineto, Nsight Systems, Chakra, GOAL and CTA bundles (#176).

- A Kineto trace with GPU work but no `ProfilerStep` markers was treated as one step without a word, so `--warmup-steps` and `--max-steps` did nothing. CTA now warns about it, as it did for Nsight Systems and JAX traces (#176).

- `cta plot` printed the warning that `--warmup-steps` is larger than the number of steps up to four times. `cta plot` and `cta compare` now print it once for each run and start it with the run's label. When a run has traces in several formats, only the one that is used is checked (#176).

- A label with the name of a result column replaced data without a word. With `--labels a,delta`, the kernel tables showed the difference in the place of the second run's times. Others, such as `a,a_count`, crashed with a Polars error. Both are now an error that asks for other labels (#167).

- `cta analyze 'run/*/trace.json'`, with the pattern in quotes, crashed with a Polars error. The run got the label `*`, which Polars reads as "every column". A label such as `*` or `^a.*$` given with `--labels` or in a manifest crashed too. Any such label now works. A folder in the pattern that is only a wildcard no longer names the run, so the label here is `run` (#176).

- When the traces of two runs had the same file name and both lacked step markers, only one warning was printed. Each run now gets its own, which starts with the run's label in the report. This also applies to `cta.compare` in Python (#176).

- `cta` printed a warning as two lines, with the path and source line of the CTA code that raised it. It is now one line, `warning: <text>`, and `--log-file` records it. Warnings from other packages look as before. The log file also gets the repeats that Python hides. In Python, CTA's warnings have the new class `cta.log.CtaWarning`, a kind of `RuntimeWarning`, so existing filters still work. Plugins raise one with `cta.log.warn` (#176).

- There was no way to see what CTA did when a result was wrong, empty or slow. Every command now takes `-v` and `-vv` to show it on stderr, `--log-level` to choose the level per module, and `--log-file` to write it to a JSON lines file. `CTA_LOG` sets the level for every run. It shows which files were found or skipped and as which format, the options in force, whether each trace came from the cache or why not, the rows in each table and how many the rank, device and step options leave, which aspects ran and why the others did not, trials and metrics without data, the numbers behind each gate, plots that were skipped, plugins, times and errors. For `cta profile` it shows the profiler, the rank, the exit code and time of the program, what the profiler wrote and the tables in the bundle, also from the process that runs the program under `kineto`, `jax` and `chakra`. A program with options of the same names still needs `--` before it in `cta profile`: without it, CTA stops with an error that says so (#176).

- Nothing said what a trace reader guessed or left out, such as ranks taken from the order of the files, kernels outside every step, GPU metrics that cannot be read or an old `.sqlite` used in place of a newer report. `-v` now shows this and `-vv` shows the details, also when the tables come from the cache. Adapter plugins can do the same with `cta.ingest.cache.note`. The new adapter versions are kineto 2.14, nsys 2.13, ncu 2.3, jax 2.8, chakra 1.6, chakra_host 1.7, goal 1.3, cta 1.3, trtexec_timing 1.2, trtexec_profile 1.4, trtexec_engine 1.3 and jtop 1.5, so traces are ingested again once (#176).

- Plugins and notebooks had no way to log through CTA. The new `cta.log` module has event loggers, timed blocks and sessions that print the records on stderr or append them to a JSON lines file. See `docs/extending.md` (#176).

- Malformed YAML or incorrectly shaped manifest groups and configuration options could produce a traceback and exit code 1. `cta compare` and `cta plot` now identify the offending key or YAML syntax position and exit with code 2. Previously tolerated forms are now rejected: strings for `ranks` or `devices` (such as `"01"`, formerly read character by character), `tags` expressed as a list of pairs, and `trials: false` alongside `path` (#153).

- Missing traces and invalid export paths could print a traceback; the CLI now reports the path and exits with code 2. Unsupported report formats fail before analysis. Plotting a manifest now respects an explicit cache directory instead of ignoring it, and a profiler killed by a signal returns the shell-compatible exit code (#53).

- A misplaced gate could silently disable a regression check. Unknown keys under `config` and at the top level of a manifest now raise an error, even if their value is null or they only hold a YAML anchor. Manifest gates accept percentages such as `"+5%"` just like `--gate`. Both `cta compare` and `cta plot` now reject boolean thresholds such as `true`, which used to mean 1% (#52).

- Null YAML options, group IDs, labels and tags now use their defaults. Passing a trial group to `analyze` or `compare` now honors explicit labels without changing the original group. In `resolve_trial_group`, an empty label or tag mapping clears that field for every source type (#52).

- Comparing manifest groups with the same label could fail with a Polars traceback. The comparison now stops before ingesting traces and names the duplicate label and the groups that use it. Manifests that ran only aspects without this problem, such as `latency` or `overlap`, also need distinct labels now (#154).

- A quoted `"false"` in a YAML or TOML manifest previously turned on `allow_missing_gates`, allowing a misspelled gate metric to pass. The option now requires a boolean, and a null value still means false (#151).

## 0.2.0 - 2026-12-30

The first release on PyPI. Many of the numbers CTA reports are corrected, so results can differ from 0.1.

- A `.cta_cache` folder that came with someone else's files could make CTA read a Parquet file anywhere on the disk as a cached table. CTA now ignores a cache entry that points outside its own folder and reads the trace again.

- Installing CTA needed a clone of the repository and a C compiler. It is now on PyPI: `pip install compute-trace-analysis`. There are wheels for Linux (x86_64 and aarch64) and for macOS on Apple silicon, for Python 3.12 and 3.13. Other systems compile it from the source package.

- The package allowed dependency versions that CTA does not work with. With the oldest ones, `cta` stopped with an error before doing anything. It now needs Polars 1.22, Typer 0.16 and, for plots, Matplotlib 3.9 or newer.

- With Polars 1.x, GOAL files could not be read, and neither could Nsight Systems exports whose MPI calls have no names. Both now work.

- A CTA bundle could list a table outside its own folder, and CTA copied that file into its cache, whatever it was. Reading such a bundle is now an error. This includes tables behind a symbolic link that leads out of the folder, so copy those into the bundle. `cta cache clear` removes files that were copied before (#44).

- Reading several CTA bundles as one run kept a row per bundle for each CUDA and OS runtime function. The rows are now summed by function name, as the nsys and kineto adapters do. The cta adapter's version is now 1.2, so bundles are ingested again once (#44).

- `cta plot --kind topk` could not draw a cProfile or perf bundle and stopped with `No entity breakdown table`. It now shows the Python or native functions that take the most time, or that changed the most between two runs.

- The legend of `cta plot --kind timeline` covered the bars. It is now next to them.

- `cta plot --kind timeline` stretched each run to the full width, so a short run looked as long as a slow one. Compared runs now have the same time scale.

- `cta plot --kind topk -O table=by_layer` ignored the option when a TensorRT run also had query times, and drew one bar for the whole run. It now plots the layers.

- The scripts in `examples/` only ran on traces you had to bring, and the example manifest named folders that do not exist. There are now four examples that run as they are: two versions of a Python script, GPT-2 at two batch sizes, ResNet-50 in FP32 and FP16, and a Chakra trace with two GOAL schedules. The details of the README moved to `docs/` and `CONTRIBUTING.md`.

- Times and sizes too large for 64 bits wrapped around. A Chakra `duration_micros` that does not fit in 64 bits of nanoseconds became a short duration, and an XPlane event near the end of the range could end before it started. A `.pftrace` file with such a time crashed with an `OverflowError`, and a JAX trace longer than 2^63 ns with a Polars error. All of these are now an error that says which node, event or trace it was. Page and sector counts of Chakra storage nodes are read as 32-bit numbers, as Chakra defines them. The chakra adapter's version 1.5 covers this too (#30).

- A Chakra attribute that should be a number but was not, such as the text `abc`, a NaN or a list, was read as 0. A send with such a `comm_dst` went to rank 0, and such a `comm_size` hid a good `tensor_size`. These attributes now count as missing. Text after a NUL byte was ignored, so `42\0junk` was read as 42, and text or a float above the signed 64-bit range became 2^63 - 1 or 0. Numbers up to 2^64 - 1 are now exact. A larger `comm_size`, `tensor_size` or `num_ops` is an error that names the node, and a larger rank or tag is capped like other large integers. A `pg_name` stored as bytes is now read as text instead of `0`. The chakra adapter's version is now 1.5, so its traces are ingested again once (#30).

- A field number of 2^32 or more in a Chakra `.et`, `.xplane.pb` or `.pftrace` file was cut to its low 32 bits, so field 2^32 + 1 of a damaged file was read as field 1 and could set a node id or a timestamp. Numbers from 2^29, the first that protobuf does not allow, to 2^32 - 1 were skipped. Such a file is now an error (#30).

- A plugin registered before the first lookup could be replaced by the built-in it was meant to override, and so could an installed plugin for the `perf` profiler. A plugin now replaces a built-in of the same name whichever is imported first, and keeps its position and aliases. Threads that made the first lookups at the same time could also miss plugins, as could every lookup after a failed import. Lookups now wait until all plugins are loaded, and the next one retries a failed import (#42).

- On NumPy 2.6, looking up steps and scopes could emit a `FutureWarning` or fail when warnings were treated as errors. JAX, Kineto and Nsight Systems traces now keep the same step and scope assignments without the warning (#156).

- The Kineto and JAX JSON readers could silently replace a `}` closing the events array with `]`. They now reject mismatched brackets in the trace structure. Kineto 2.13 and JAX 2.7 refresh cached tables so previously accepted traces are checked again (#29).

- Rows with the same value came out in a different order on each run, so two JSON reports of the same traces could differ. In one TensorRT comparison 59 of the 187 rows of `by_layer` could move. The hotspot tables of the `cpu` aspect and the `roofline_<label>` tables changed order as well. The `share_pct` of a single run could differ in its last digits, because the total was added up in that changing order. Rows with equal values are now sorted by name, `roofline_<label>` by kernel time and the `matrix_<label>` tables of `traffic_matrix` by rank, and the total is added up in name order (#146).

- The warning that a trace has no step markers only appeared the first time the trace was read. Once its tables were in the cache, nothing said that the steps were guessed or that the whole trace counted as one step. The JAX warning about HLO modules that cannot be read was lost the same way. Warnings are now saved with the cached tables and repeated on every run. The nsys adapter's version is now 2.12 and the jax adapter's 2.6, so their traces are ingested again once (#145).

- A failed gate said how much slower a run got, but not what that costs. With `--cost-per-gpu-hour`, `--gpus` and `--hours-per-month`, or `cost` under `config` in a manifest, `cta compare` now prints a monthly estimate below each failed gate on `mean_step_ms` or `throughput_per_s`, with the steps, skipped warm-up steps and runs it is based on. Other metrics get no amount, and neither does a change between two groups of several runs that is not significant. A plugin aspect names the metrics that can have a cost with `run_time_metrics` in `register_aspect`. With or without these options, the JSON report now has every field of each failed gate in `gate_violations`, and the runs, steps and skipped warm-up steps of each group in `scalars.latency` (#59).

- CPU hotspot tables overstated functions and modules that appeared in only some trials. Their time and counts now include zero for trials that recorded the metric without that function or module (#51).

- The `os_runtime` aspect counted lock waits such as `sem_wait` as both lock time and sleep/poll time. They now count only as lock time. The `by_syscall` table now sums all shards of a trial and includes zero for a syscall missing from a trial that recorded other calls. Its call counts are no longer rounded to whole numbers, so a mean can be 1.5 (#32, #51).

- Collectives in JAX traces had 0 bytes and no group, so they had no bandwidth, and a collective over part of the devices was treated as one over all of them. An allreduce between 2 of 8 devices got the bus-bandwidth factor of 8 (1.75 instead of 1), and wait skew compared calls of different groups. The size, data type, group and group size now come from the compiled programs in the `.xplane.pb` file, which must be next to the `.trace.json.gz` file, where JAX writes it. Without it they stay empty (#82).

- Newer JAX versions name collectives after their functions, such as `ppermute.3` or `psum_invariant.28`. On the CPU backend these were counted as compute and missing from the `network` aspect. They are now found by their HLO opcode. The jax adapter's version is now 2.5, so traces are ingested again once (#82).

- The JAX adapter counted the small host-to-device copies that XLA makes before an all-reduce as collectives, because they carry the name of its HLO op. In one two-GPU capture they were 96 of the 114 calls in `network_ops`, and their time was in the `comm` category. Copies and memory sets are now always `memcpy` (#81).

- The `topk` plot cuts names to 32 characters, and kernels with the same first 32 were drawn on top of each other, so only the longest bar could be seen. In one Kineto capture the top 20 kernels took up 15 rows. Such names now get a number, as in `sm80_xmma_gemm_f32f32_f32f32_f32 #4`, and `(anonymous namespace)::` is left out of the labels (#139).

- `cta plot` only rejected an unknown `--format` when it saved the figure, after reading and analysing the whole trace. It now checks the format first. It also accepted Matplotlib formats that the help does not list, such as `gif` and `eps`; only `pdf`, `svg` and `png` are accepted now (#136).

- `cta profile tensorrt` used to add `--separateProfileRun` even on TensorRT 11, where separate profiling is always enabled and the flag is deprecated. CTA now omits the flag only when the selected `trtexec` help marks it deprecated or lists `--exportProfile` without it. If the help probe fails or is inconclusive, the flag is retained to preserve timing exports on older versions and let the capture report startup errors normally (#124).

- When `cta profile nsys -- torchrun` ran once per Slurm node, the bundles of all nodes numbered their ranks from 0, so analyzing them together merged ranks of different nodes. Only tables in which every row had rank 0 were moved to the node's own rank. All ranks of a capture now move together: the second of two nodes with 8 ranks each has ranks 8 to 15 (#26).

- A trace without step markers is treated as one step, step 0, but calls made before its first kernel or after its last one had step -1, and plots limited to that step left them out. In one Nsight Systems capture these were 1,219 of 1,762 runtime calls. Runtime calls, and the MPI and UCX calls of Nsight Systems, are now all in step 0. Kineto and JAX traces had the same problem. The kineto adapter's version is now 2.12 and jax's 2.3, so those traces are ingested again once too (#26).

- Ranks that each see their GPU as device 0, because the launcher sets `CUDA_VISIBLE_DEVICES`, were merged into one rank when one Nsight Systems report held them all. They are now separate ranks, told apart by the GPU behind the device number (#26).

- GPU metrics of an Nsight Systems report with several ranks all went to its first rank. Each rank now gets the samples of its own GPUs. Samples of a GPU that no profiled process used are left out: on a machine with one busy and one idle GPU, `sm_active_median_pct` came out as 0 (#26).

- Nsight Systems reports with different numbers of processes could give the same rank twice: a report of two processes and one of a single process gave ranks 0, 1 and 1. A report's ranks now follow those of the reports before it. GPU metrics got the number of their report as their rank, so the metrics of a second two-process report were matched to rank 1 of the first. They now get a rank of their own report (#26).

- An Nsight Systems export crashed if it had no `StringIds` table or if an MPI or UCX call in it had no name, and a call that never ended got null times. Without an `MPI_COMMUNICATORS` table, all MPI calls were dropped. They are now read without that table. Their group size is then unknown, so an allreduce counts as its buffer times the number of ranks, which is what nsys records. Calls without a name or an end are left out, and a call without a communicator has an empty group instead of a null one (#26).

- MPI captures from nsys versions that name a communicator only by its handle failed with `no such column: commUid`. NVIDIA documents that layout for 2024.1 and 2025.5. These captures are now read, with group sizes but no group names, because a handle differs between ranks. The nsys adapter's version is now 2.11, so traces are ingested again once (#26).

- When a rank ran two loops that both number their steps from 0, such as one per GPU, `--warmup-steps` and `--max-steps` picked steps by row but kernels by step number, so they kept kernels of the other loop. On a two-GPU capture, `--max-steps 1` counted 32 kernels instead of 16, and `--warmup-steps 1` kept the 16 kernels of the step it had dropped. Each kernel, network call and runtime call now goes with the latest step of its number that had started. Steps of the same number that overlap in time, as when two threads run the same loop, count as one step and are kept or dropped together. Plots use the same rule, so `steps=a:b` no longer mixes the loops (#98).

- `--max-steps 0` and negative values were read as no limit, and a negative `--warmup-steps` was ignored. Both are now errors, on the command line, in a manifest and in the Python API (#25).

- Step slices were cached under the memory addresses of their tables, and an address can be reused once a table is freed. An aspect that slices a temporary table could then get the slice of another trial. The cache now keeps the tables it has sliced until the run ends (#25).

- `--warmup-steps` and `--max-steps` kept kernels of dropped steps when the GPU ran them during a kept step, so late warm-up kernels were counted. Network calls and runtime calls had the same problem. Only work that belongs to no step is now kept by its time. `overlap` leaves the time a GPU spent only on dropped work out of its window, and counts a GPU that ran nothing in the kept steps as idle (#25).

- A Kineto trace without GPU work counted its CUDA API calls in `runtime` but left `runtime_calls` empty. The calls are now listed there with their steps (#24).

- A JAX host trace without device ops lost its `StepTraceAnnotation` steps and its API call totals, and all its calls had step -1 in `runtime_calls`. Its steps and runtime totals are now written, and its calls are matched to its steps (#24).

- A Kineto kernel launched after a nested `ProfilerStep` range had ended got step -1, although the outer range was still open. It now belongs to the innermost range that is still open (#24).

- The JAX adapter deleted device ops that were launched in an outer step after an inner one had ended, or in a step that another host thread's step overlapped. They were missing from `kernels` and `network_ops`, so kernel and communication times came out too low. These ops are now kept and belong to the innermost step that is still open (#24).

- When steps nest or overlap, a host call made after an inner step had ended got step -1 in `runtime_calls`, although the outer step was still open. MPI and UCX calls in `network_ops` had the same problem. Only the latest step to start was checked. Each call now gets the innermost step that is still open. The jax adapter's version is now 2.2, kineto's 2.11 and nsys's 2.10, so traces are ingested again once (#24).

- When `cta profile tensorrt` was given its own `--exportTimes`, `--exportProfile` or `--exportLayerInfo` path and `trtexec` did not write that file, a file left there by an earlier run was imported as the new result. CTA now ignores a file that has not changed since before the run, and warns (#133).

- `cta.profile_command("tensorrt", ..., cwd=...)` looked for a relative `--exportTimes`, `--exportProfile` or `--exportLayerInfo` path in the caller's directory, although `trtexec` writes it in `cwd`. The export was lost, or a file of the same name in the caller's directory was read instead. The path now starts from `cwd` (#133).

- `cta profile tensorrt` reported success without a word when `trtexec` exported no timings, and the bundle had no steps or kernels. TensorRT 10 and older do this when they capture the layer profile without `--separateProfileRun`, as with `--opt separate_profile_run=false`. CTA now warns and names the flag. The layer tables are still written (#131).

- TensorRT layer precisions were read from `ParameterType`, which is the layer's kind, so most layers were listed as `CONVOLUTION`, `CONSTANT` or `REFORMAT` and `low_precision_layer_pct` came out too low: 17.8% for a ResNet-50 that runs fully in FP16. The precision now comes from the data type of the layer's first input or, if it has none, its first output. The trtexec engine adapter's version is now 1.2, so layer info is ingested again once (#103).
- TensorRT layer profiles reported the total `timeMs` across all runs as the average when `averageMs` was missing. The fallback now divides the total by the file's run count, or leaves the average unset if the count is missing or invalid. Profiles with more than 100 initial unknown averages ingest correctly. The layer-fusion report excludes trials with any unknown average from total layer time and per-layer timing, and shows per-layer details only when each group has complete trial timings. The trtexec profile adapter's version is now 1.3 to refresh cached tables (#102).
- An Nsight Systems trace without step markers is treated as one step, step 0, but its kernels and NCCL calls were left outside every step, so step-based plots had no position for them. They are now in step 0, as in Kineto and JAX traces (#26).

- NVTX ranges such as `writer_0` or `limiter_1` were read as Nsight Systems steps, because `iter` matched the end of a word. `iter`, `iteration` and `inference` must now start a word, as in `train_iter_3` or `TrainIter 3`. Names ending in `step`, such as `timestep_4`, are still steps. A step number above 2147483647 used to wrap around or crash, and its range is now an ordinary scope. The nsys adapter's version is now 2.9, so traces are ingested again once (#45).

- An Nsight Systems export that keeps GPU metrics as text crashed on entries that are not numbers, such as a device name, or when its metric table had neither a `data` nor a `value` column. Such entries are now skipped, as are NaN and infinite values, and an export without either column has no GPU metrics (#45).

- Checking whether a `.sqlite` file is an Nsight Systems export left the database open. It is now closed, also when the file is not a database (#45).

- An Nsight Systems export with `#`, `?` or an escape such as `%20` in its path was not recognized in a directory, and naming the file itself failed too. With `#` or `?`, CTA opened the path cut off at that character, which created an empty database there. Such paths now work (#45).

- A manifest in a directory such as `sweep[1]` could not use a glob for its trials, and could pick up the traces of a sibling `sweep1`. Only the trial path is read as a glob now, not the manifest's own directory (#120).

- A directory of per-rank CTA bundles with brackets in its name, such as `multi[red]x`, used to fail with a Polars `ComputeError`, and one such as `run[1]` or `run*` could take in the tables of a similarly named directory. Each table is now read from its exact path. The CTA bundle adapter's version is now 1.1, so bundles are ingested again once (#120).

- A cache directory with brackets in its name, such as `cache[/v1]`, used to crash `analyze`, `compare`, `inspect` and `plot` with a Polars `ComputeError` on the second run, because Polars read the path as a glob. It could also match a similarly named directory: `cache[1]` read the tables in `cache1`, and `cache*` added the rows of `cache_b`. Cached tables are now read from exactly the path given (#120).

- A bracketed bundle label such as `run[/v1]` could crash `cta profile`, while a label such as `[red]` could disappear from the table title. Labels and output paths now print literally. Row counts also use exact Parquet paths, so adapter-backed profilers such as Kineto can write bundles to bracketed directories (#116).

- The `plot` command used to interpret bracketed figure paths and skip reasons as Rich markup, which could interrupt plotting or drop parts of the message. Paths and skip reasons now print literally (#115).

- The `analyze` and `compare` commands used to crash or omit parts of exported paths containing Rich markup. Export paths now print literally, including brackets, without changing the report format (#114).

- Terminal reports used to interpret bracketed labels and model names as Rich markup, which could crash report rendering. Report text now prints literally while keeping the existing colors. Table titles now show the aspect name in brackets, which Rich used to drop as a tag (#38).

- The `critical_path` aspect counted a point-to-point transfer twice in `cp_comm_mb` when both its send and its receive were on the critical path, since each end adds its full size, so a 10 MB send reported 20 MB. On a real 2-rank NCCL capture of four 16 MiB sends, it reported 83.9 MB instead of 67.1 MB. A transfer now counts once, whether one or both of its ends are on the path. A receive that has no matching send in the trace still counts its own bytes. `DagGraph` has a new `matched_send` field after `size_bytes`, and the Cython `solve_dag` takes it as a new argument. `tests/real_traces.json` adds that 2-rank capture, made with `scripts/e2e/p2p.py` (#22).

- The `critical_path` aspect divided `share_Compute` and `share_Exposed-Comm` by compute plus communication time instead of the critical path, so the two always added up to 100% even when `memory`, `storage` or other Chakra ops took most of the path, and a graph without nodes still reported shares of 0. The `breakdown` and `critical_path` plots stacked only those two, so their bars fell short of the path. The shares are now of `critical_path_us`, a new `share_Other` holds the rest, so a path made mostly of such ops gives the regime `Other-Dominated`, and a group whose critical path is 0 reports no shares. A new `cp_other_us` summary metric holds that time, and both plots stack it on top (#22).

- The `critical_path` aspect gave meaningless times for PyTorch host traces from `cta profile chakra`. PyTorch's ExecutionTraceObserver records no durations, so every op weighed 1 us, and its `ctrl_deps` name the op an op runs inside, not one it waits for, so the graph was the call tree and `critical_path_us` came out as the nesting depth. `cta profile chakra` now runs a CPU-only Kineto profile alongside and adds each op's duration to the host trace as `cta_op_times`. The adapter chains a rank's ops in the order they started and weighs each by its own time, without the ops inside it, so `critical_path_us` is the rank's host busy time and `rank_skew` no longer counts nested time twice. The process and thread entries are no longer nodes. A host trace without those durations now has null `duration_ns`: `critical_path` then reports only the graph's size and depth, and `rank_skew` leaves out its compute metrics. Chakra host traces that carry their own `dur_us` and dependencies are read as before. The chakra profiler is now version 1.1 and the `chakra_host` adapter version 1.6, which refreshes cached tables (#21).

- The `critical_path` aspect gave `dag_depth` the unit `hops`, but it counts nodes, so a graph of one node has depth 1. The unit is now `nodes` (#21).

- Nullable integer id columns in the execution-graph tables went through float64 on the way to NumPy, so ids were read as float bit patterns and dependency edges stopped matching. Edge rows with a null `rank`, `src_id` or `dst_id` are now left out, a node with a null `rank` or `node_id` raises `ValueError`, a send or receive with a null `src_rank`, `dst_rank` or `message_tag` is not linked, and a null `size_bytes` counts as 0 (#21).

- A negative duration made the execution-graph solver ignore that node's outgoing edges, a NaN duration in the first row turned the critical path and mean slack into NaN, and a comm op with a null duration missed the nominal wire cost. A null, negative or non-finite `duration_ns` now gives a `RuntimeWarning` and counts as 0, or as the nominal wire cost for a comm op. The Cython solver behind it raises `ValueError` for weights that are not finite (#21).

- In an execution graph with a cycle, every node on or behind the cycle was added to the order without passing its finish time on, so all of them started at 0, and a cycle in front of a four-node chain gave a critical path one node long. These nodes are now ordered by a depth-first search, and only the edges that point back into the cycle are left out, in the slack pass as well. The cycle still gives a `RuntimeWarning` (#21).

- `dag_depth` in the `critical_path` aspect counted the nodes on the slowest path into each node, so a short branch with a long op hid a longer chain behind it: `1 -> 2 -> 3 -> 5 -> 6 -> 7` joined by a 1000 ns op `4 -> 5` gave 4 instead of 6. It is now the number of nodes on the longest path, whatever the durations, so regression gates on `dag_depth` may see higher values. The critical path and slack do not change (#21).

- The network aspect's detail tables and per-bucket times disagreed with its summary. `by_operation` worked out `speedup` as baseline / candidate, so doubling bus bandwidth showed 0.5 there and 2.0 in the summary; for bandwidth it is now candidate / baseline. `by_api` and `by_operation` summed calls and time over the trials, so a group with three identical trials looked 50% slower than one with two. They now average over the trials that recorded each key, and their `<label>_count` columns are floating-point means. `time_ms|<api>|<op>|<bucket>` added up every rank's calls, posted ones included, while `comm_time_ms|<api>` was the per-rank mean of timed calls, so on 8 ranks a bucket could read 8 times its API's total. Both, and `by_api`, are now the mean per (rank, device) endpoint of timed calls, so an API's buckets add up to its `comm_time_ms`. On a single-process multi-GPU trace that is time per GPU; before, `comm_time_ms` summed every GPU of the process. Regression gates on these metrics may see lower values. `by_operation` no longer lists calls with no message size as `op|unknown` at 0 GB/s. `compare_entity_tables` takes a `lower_is_better` argument for values where higher is better (#19).

- `--devices` dropped host MPI and UCX calls (device -1) from the network aspect and the `network_bandwidth` and `network_matrix` plots, so on an MPI trace they came out empty. Host calls of the selected ranks are now kept, and the aspect also applies `--ranks` and `--devices` to traces without step markers. Both plots summed over trials, so a group with more trials drew hotter matrix cells and took more of the `top_k` bandwidth bars; they now use the mean per trial (#19).

- Bundle metadata (`bundle.yaml`, `bundle.yml` or `bundle.json` in a run directory) is now read as UTF-8, the encoding `cta profile` writes it in. Before, it was read in the locale's encoding, so a run directory whose metadata held a character such as `é` or `—` failed with `UnicodeDecodeError` under an ASCII locale such as `LC_ALL=C`, and came out garbled under a Latin-1 one.

- TensorRT imports used to crash on a null `startComputeMs`, report null precision as `NONE` and replace a zero layer median with the average. Queries missing either compute timestamp are now skipped, precision falls back to the next available field (or `UNKNOWN`), and a measured zero stays zero. Null engine layer names and tactics no longer appear as `None`; layer types and tactics use their alternate fields when available. Timing and engine adapters v1.1 and profile adapter v1.2 refresh the affected cache entries (#47).

- The overlap report now includes GPU kernels that finish after the CPU step that launched them. Before, a busy GPU could appear completely idle when its work started after the last selected step ended (#34).

- Network wait skew now matches collective calls across devices even when they share a rank. When the group size is missing, bus bandwidth counts distinct (rank, device) pairs seen in collectives within each API and group. This assumes every observed endpoint participates. Without group identifiers, separate replica groups can inflate bandwidth and mix unrelated calls in wait skew. Before, an eight-device allreduce on one rank used a factor of 1 instead of 1.75 and reported no wait skew (#19).

- CPU function and module times, calls and samples are now per-rank means, like total CPU time. Previously, adding ranks inflated these values. `by_function` and `by_cum_time` now separate same-named functions by `module` so nested frames in different modules stay separate. The `<label>_count` column in `by_function` is a floating-point mean instead of a rounded integer. CPU tables without a rank column use rank 0 (#33).

- The ingest cache is now safe to share between processes. Before, every `cta` process wrote its Parquet tables straight into the shared cache entry, so two processes ingesting the same trace could overwrite each other's files halfway through, and a third could read a half-written table once `_meta.json` appeared. Each ingest now writes into its own staging directory, moves the finished tables into the entry and writes `_meta.json` last. A failed ingest leaves no entry behind, and the `.sqlite` that `nsys export` writes no longer stays in the cache. The cache key also missed some edits: a same-size change to a file over 4 MiB between the sampled windows, and a change to a table of a `cta_profile.json` bundle, which was never hashed. Files over 4 MiB now add their modification time to the key, and bundle keys cover the tables the manifest lists. Existing cache entries for files over 4 MiB and for CTA bundles are ingested once more, and so is a large trace copied without keeping its modification time (#17).

- The Cython kernels behind timeline overlap, innermost-range lookup, launch resolution, GOAL piece parsing and DAG edge linking now check their inputs. Before, they trusted array lengths, block and byte ranges and parent indices, so a mismatched call read or wrote past the end of a buffer and could crash the process, and a parent cycle made the range walk loop forever. These calls now raise `ValueError`, or `OverflowError` for a negative GOAL byte offset. The launch resolvers also accept read-only NumPy arrays (#16).

- The Arrow string exporter now checks its offsets before handing them to Polars. Before, offsets that went backwards, started below zero or ran past the end of the bytes were passed through as they were, and Polars read outside the buffer and crashed. A `uint64` end above `INT64_MAX` wrapped round to a negative offset in the same way. These offsets now raise `ValueError`. Read-only NumPy arrays are accepted, and a failed export no longer leaks memory (#15).

- A sidecar's raw files are now staged next to the primary profiler's, not inside them. Before, a primary that searches its raw directory picked up the sidecar's files too, so `cta profile chakra --sidecar jtop` crashed when it read `jtop_samples.json` as a Chakra trace. With `--keep-raw` the sidecar's files still end up in `<out_dir>/raw/sidecar/` (#13).

- Kineto reads collectives from PyTorch 2.14 and later. On the legacy NCCL process group, a coalesced all-gather or reduce-scatter kernel is launched after its `record_param_comms` op has ended, so it had no sizes and counted 0 bytes; it now takes them from that op. The nccl2 backend, the default from PyTorch 2.15, names its calls `allGatherSingleImpl`, `reduceScatterSingleImpl`, `allToAllSingleImpl` and `all_to_all_v_single`; these now map to their base operations, so all-gather counts its output bytes. Adapter 2.10 refreshes cached results. `tests/real_traces.json` adds a 4-rank capture of these calls on both backends, made with `scripts/e2e/collectives.py` (#85).

- Kineto now groups PyTorch's coalesced all-gather and reduce-scatter, `all_to_allv` and `gather_single` with their base operations. Coalesced all-gather counts output bytes instead of input bytes. Adapter 2.9 refreshes cached results (#83).

- jtop interpolates missing timestamps between samples, treats unavailable sensor readings as zero and counts CPU cores that appear later in the trace. Adapter 1.4 refreshes cached results (#48).

- The Kineto JSON parser raises `MemoryError` when it runs out of memory while setting up a chunk. Before, it could call `free()` on uninitialised pointers and crash the process (#14).
- JSON reports now use `null` for NaN and infinite values, including Cohen's d when two groups have different means and zero variance. The in-memory statistics stay unchanged (#36).
- JAX XPlane and Nsight Systems keep launch times in integer nanoseconds. Rounding at step boundaries could drop JAX operations or put kernels in the wrong step. Kineto launch times also stay exact, so a kernel launched just after an operation ends no longer lands in that operation's scope. Adapters jax 2.1, kineto 2.8 and nsys 2.8 refresh cached results (#23).
- A rank in a file name now needs a `rank` or `.r` prefix, as in `trace_rank3.sqlite` or `trace.r3.json`. A bare number counts only in Chakra's `trace.3.et` form, up to 5 digits. Before, any digits between dots were read as a rank: PyTorch Profiler's default `worker0.<timestamp_ns>.pt.trace.json` gave a 19-digit rank and ingestion failed on the Int32 rank column, and `llama3.1.nsys-rep` became rank 1. A rank too large for Int32 now falls back to the file's position, as a name with no rank does. That position counts numbers by value, so `ddp.10.sqlite` comes after `ddp.9.sqlite`, as `nsys profile -o ddp.%q{RANK}` names them. Adapters nsys 2.7, kineto 2.7, chakra 1.4 and chakra_host 1.5 refresh cached results that kept a wrong rank (#10).
- Markdown tables escape pipes and replace line breaks with spaces in headers and cells. Network metrics such as `comm_time_ms|nccl` no longer shift the remaining columns (#37).
- Nsight Compute now scales prefixed counters correctly, handles incomplete CSV rows and null rule fields, and keeps findings linked to their kernels across files. Adapter 2.2 refreshes cached results (#20).
- `cta profile ncu --opt csv=true` now asks ncu for base units, as the report converter does. ncu used to write times and sizes with prefixes such as `us` and `Mbyte`.
- A directory holding an Nsight Compute report and its CSV exports, such as `gemm.ncu-rep` with `gemm_raw.csv` and `gemm_details.csv`, now has each kernel read once. Discovery skips the CSVs; before, roofline totals counted every kernel once per file.
- A metric that a group has no values for now has a null `delta_pct`, `<label>_delta_pct`, `delta` and `speedup`, instead of a change worked out from a mean of 0. A zero baseline under a non-zero candidate gets a null `delta_pct` as well; `speedup` is null when it would divide by that zero, and stays a real ratio otherwise (0 for a lower-is-better metric that goes from 0 to 50). Before, a zero baseline showed as no change and passed any gate, and a candidate without values counted as a 100% drop, which passed a latency gate. A gate on such a metric is now an error that names the metric, aspect, candidate and reason, unless `--allow-missing-gates` is set; the other candidates are still checked. A change of 0 to 0 is still 0%. NaN means and changes that overflow are null too, so JSON exports never hold `Infinity` from these columns (#60).
- Regression gates check what they say (#9):
  - A negative gate such as `throughput_per_s:-10%` used to pass a 20% throughput drop and fail a 20% gain. The sign of a gate is now ignored, and its size is how much worse the metric may get.
  - Gates take each metric's direction from the aspect that reports it, so a drop in `busbw_GBps|...`, `gpu_busy_pct`, `comm_overlap_pct`, `weighted_sm_pct`, `fusion_ratio_pct`, `mean_slack_us` and the other higher-is-better metrics now counts as a regression. Before, a 50% drop in any of them passed a `+5%` gate. This also flips `total_steps`, `world_size`, `unique_kernels`, `unique_functions`, `median_msg_kb`, `p95_msg_kb` and `max_msg_kb`, which their aspects declare higher-is-better.
  - With three or more groups no gate was checked, so `cta compare` exited 0 whatever the candidates did. Each candidate is now checked against the baseline, and `GateViolation.candidate` names the one that failed.
  - A gate on a metric whose change is null or NaN, or that only appears in a summary with no change column, is an error unless `--allow-missing-gates` is set. It used to count as no change. A NaN or infinite threshold is rejected.
  - Summaries made by `stats.compare_scalar_metrics` end in a `lower_is_better` column. It is in JSON and CSV exports and hidden in the terminal and Markdown. Custom aspects that build their own summaries can add it; without it the direction is guessed from the metric name, as before.
  - Group labels that would give two summary columns the same name, such as `a` next to `a_std` or a group called `metric`, are now an error. They used to overwrite one another silently.
- `cta compare` no longer compares the candidate with itself when two inputs have the same name, such as `baseline/run` and `candidate/run`, and `--labels` gives them different labels. `run_comparison` and manifests now reject groups that share an id (#8).
- GOAL text: a `/*` inside a `//` or `#` comment no longer hides the rest of the file, and a line may hold several block comments (#28).
- `energy`: energy per query is the whole run's energy divided by the whole run's query count. `--warmup-steps` and `--max-steps` used to cut the query count but not the energy, because the telemetry has no clock in common with the steps, so the result could be off by 10x or more. Peak power on a multi-device run is now the sum of each device's peak, so it can no longer be below average power. Energy is read from the counter's range, so a counter that starts above zero or samples out of time order no longer skew it (#18).

## 0.1.0 - 2026-12-16

### Trace adapters and ingestion
- Multi-format trace discovery, declarative YAML manifests (`compare --manifest`), and content-addressed Parquet caching with per-run in-memory table reuse (`cta.ingest`).
- Distributed graph adapters: Chakra-ET (`.et` protobuf shards and host execution trace JSON, including `STORAGE_NODE`, `DATA_OP_NODE`, and `pg_name` attributes; PyTorch host traces take message sizes and peers from their recorded arguments and count each collective or send once) and GOAL (`.goal` text and SPCL `.bin` binary schedules with per-node `cpu` and `nic` metadata).
- GPU timeline and kernel adapters:
  - PyTorch Profiler / Kineto (`.json`, `.json.gz`) with per-rank clocks, device IDs, launching-thread CPU scope and `ProfilerStep#N` attribution, `runtime_calls`, and NCCL `network_ops`; CPU-only traces keep their steps.
  - NVIDIA Nsight Systems (`.sqlite`, `.nsys-rep`) across multi-rank bundles and multi-GPU devices, ingesting kernels, memcpy/memset, CUDA runtime calls, NVTX step/scope ranges, OS runtime events, GPU metrics, and NCCL/MPI/UCX `network_ops`; a report holding several rank processes (`nsys profile -- torchrun`) is split into ranks, numbered by GPU, with kernel launches matched per process.
  - JAX / XProf (`.trace.json.gz`, `perfetto_trace.json.gz`, `.xplane.pb[.gz]`, `.pftrace[.gz]`) with `StepTraceAnnotation` step slicing, launching-thread correlation, HLO op scopes, and device/host runtime tables.
  - NVIDIA Nsight Compute (`.ncu-rep`, `.ncu-repz` via optional `[ncu]` extra, or `.csv` with unit-row parsing) extracting achieved FLOPs, DRAM traffic, roofline points, issue-stall shares, and guided-analysis `ncu_findings`.
- Edge and inference adapters: TensorRT `trtexec` timing/layer JSON and Jetson `jtop` power/energy telemetry. Timing exports get the kernel comparison (host-to-device, compute, device-to-host), as their `cta profile` bundles do.
- Canonical CTA Parquet `RunBundle` adapter (`cta`, `cta_profile.json` + `tables/*.parquet`) with raw-directory deduplication and full table-based cross-profiler / bundle-vs-raw interoperability in `cta.compare`.
- Wrapper profiler subsystem (`cta.profiling`) with CLI (`cta profile`) and Python SDK (`cta.profile`, `cta.profile_command`, `cta.register_profiler`, `cta.TraceRecorder`, `cta.ProfileResult`, `cta.ProfilerContext`), pluggable `PROFILERS` registry shown in `cta list`, optional `--sidecar` co-collection, `--keep-raw`, `--opt key=value`, `--arg` passthrough, and clean discard-on-failure semantics.
- Built-in wrapper profilers: `nsys`, `ncu`, `tensorrt` (`trtexec`/`trt`), `jtop` (sidecar/standalone), `kineto`, `jax`, `chakra`, `cprofile`, and `perf`.
- Consistent analysis filters across formats: `--ranks`, `--devices`, `--warmup-steps`, `--max-steps`, and `--scope-depth`.

### Analysis, aspects, and gating
- Core analysis library (`cta.analysis`): multi-rank execution-graph DAG critical-path and slack solver (`dag`), compute/communication overlap sweep-line and nested range lookup (`intervals`), kernel-name alignment (`alignment`), step slicing (`step_slicing`), collective/network bandwidth arithmetic (`network`), and statistical tests and trend estimators (`stats`).
- Built-in comparison aspects (`cta.aspects`): device (`latency`, `kernels`, `overlap`, `os_runtime`, `roofline`, `cpu`), distributed (`critical_path`, `collectives`, `rank_skew`, `traffic`, `schedule_equivalence`), `network`, and edge (`energy`, `layer_fusion`).
- Regression gates (`--gate METRIC:LIMIT`, `--allow-missing-gates`, exit code 2 on violation) and bottleneck-regime diagnostics (`cta.diagnosis`).

### CLI, Python SDK, plugins, and visualization
- CLI (`cta inspect`, `analyze`, `compare`, `verify-equivalence`, `plot`, `list`, `cache`, `cta --version`, `python -m cta`) and Python SDK (`cta.analyze`, `cta.compare`, `cta.inspect_trace`, `cta.verify_chakra_goal_equivalence`, `Report`).
- Lazy entry-point plugin registries (`cta.plugins` entry-point group) for trace adapters, comparison aspects, plot kinds, and exporters (`register_adapter`, `register_aspect`, `register_plot`, `register_writer`).
- Terminal Rich output plus Markdown, JSON, CSV, and static Matplotlib PDF/SVG/PNG figure exports (`[viz]` extra) covering 16 domain plot kinds (`breakdown`, `topk`/`tornado`, `traffic_delta`, `skew`, `roofline`, `scaling`, `timeline`, `overlap_timeline`, `step_trace`, `pareto`, `family_share`, `rank_heatmap`, `stalls`, `network_bandwidth`, `network_skew`, `network_size_sweep`).

### Packaging and development tooling
- Python 3.12 and 3.13 support on Linux and macOS with PEP 561 `py.typed` metadata, Hatch dynamic versioning, and Cython extension compilation (`hatch_build.py`).
- Local CI runner (`./ci-local.sh` with `--fast`, `--core`, `--linux`, and `--install-hook` for `.githooks/pre-push`) checked against `.github/workflows/ci.yml`.
