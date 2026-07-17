# Research Progress

## Milestone 1: Simulator Stabilization

The simulator now builds in an out-of-tree CMake build and can execute the baseline initialization
path. Previous build-system, compiler, ABI, queue assertion, GEMV path, and SRAM assertion issues
were resolved before this checkpoint.

Current remaining correctness blocker:

- Non-empty PIM-stage workloads can abort in the unsupported COMP transaction path:
  `extern/NewtonSim/src/common.h:346`.

## Milestone 2: Memory Instrumentation

The memory request lifecycle now exposes the timing fields needed for architectural analysis:

- `start_cycle`
- `dram_enter_cycle`
- `dram_finish_cycle`

The frozen profiler architecture uses `MemoryProfiler` as the primary research artifact. It
observes completed `MemoryAccess` objects after `dram_finish_cycle` is assigned and aggregates
summary metrics without changing scheduling, DRAM timing, or request routing.

Primary output:

```text
results/memory_summary.csv
```

## Milestone 3: Experimental Framework

Documentation added:

- `docs/research/memory_profiling_design.md`
- `docs/research/profiling_usage.md`
- `docs/research/validation_status.md`
- `docs/research/baseline_results.md`
- `docs/research/first_measurement.md`

Experiment runner added:

- `scripts/research/run_baseline.sh`

The runner stores command lines, copied configurations, stdout, runtime, simulator logs, and
profiler summaries in timestamped output directories.

## Milestone 4: Initial Measurements

Normal-completion infrastructure baseline:

- Workload: empty client trace
- Result: simulator completes normally
- Profiler output: zero-request `memory_summary.csv`

First meaningful nonzero checkpoint:

- Workload: one-token request
- Model: `Tiny-1H-128E`
- Completed requests before abort: 1
- Average latency: 35 cycles
- Queue wait: 3 cycles
- DRAM service time: 32 cycles
- Request mix: 1 read, 0 writes
- Execution path: 1 SA request, 0 PIM requests

Interpretation:

The first completed request spends most of its measured latency in DRAM service time. This is only a
checkpoint observation, not a full bottleneck conclusion, because the run aborts before completing
the PIM stage.

## Next Phase

Use measurements to identify a bottleneck and propose an optimization after one of the following:

- find a non-empty workload that completes normally, or
- resolve the existing unsupported COMP transaction blocker as a simulator-correctness task.

