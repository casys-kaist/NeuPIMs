# Memory Profiling Usage

## Build

Use an out-of-tree build directory so generated files stay out of the repository:

```bash
cmake -S . -B /tmp/neupims-build -DCONAN_DISABLE_CHECK_COMPILER=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build /tmp/neupims-build -j"$(nproc)"
```

## Run

Use `scripts/research/run_baseline.sh` to create a timestamped result directory, preserve the
configuration files, capture stdout/stderr, and copy the profiler summary to the run root.

```bash
scripts/research/run_baseline.sh \
  --sim /tmp/neupims-build/bin/Simulator \
  --config configs/systolic_ws_128x128_dev.json \
  --mem-config configs/memory_configs/neupims.json \
  --cli-config /path/to/workload.csv \
  --model-config configs/model_configs/gpt3-7B.json \
  --sys-config configs/system_configs/sub-batch-off.json \
  --out-dir /tmp/neupims-results
```

## Output

The profiler writes:

```text
<run_dir>/log/results/memory_summary.csv
<run_dir>/memory_summary.csv
```

The second path is a convenience copy created by `run_baseline.sh` when the profiler output exists.

## Metrics

`total_latency`:

```text
dram_finish_cycle - start_cycle
```

`queue_wait`:

```text
dram_enter_cycle - start_cycle
```

This currently includes core-side memory queueing, interconnect traversal, and waiting before DRAM
acceptance.

`service_time`:

```text
dram_finish_cycle - dram_enter_cycle
```

This captures the time after the request enters the NewtonSim-backed DRAM model until the response
is visible to the NeuPIMs DRAM wrapper.

## Summary Columns

- `workload`: configured model name.
- `total_requests`: completed memory requests observed by the profiler.
- `avg_latency`: average total memory latency.
- `avg_queue_wait`: average queue/admission latency.
- `avg_service_time`: average DRAM service latency.
- `max_latency`: maximum total memory latency.
- `read_requests`: completed `READ` requests.
- `write_requests`: completed `WRITE` requests.
- `pim_requests`: completed requests from PIM-stage execution, with PIM command type as fallback.
- `sa_requests`: completed requests from SA-stage execution.

## Limitations

- The timestamps currently mix simulator cycle domains: request creation is core-cycle based, while
  DRAM admission and completion are DRAM-cycle based.
- `queue_wait` is not a pure DRAM-controller queue metric yet. It includes core queue and
  interconnect waiting.
- Results are simulator-cycle based and should not be directly interpreted as wall-clock time.
- The minimum profiler emits aggregate summaries only. Raw request traces remain a separate debug
  path.

