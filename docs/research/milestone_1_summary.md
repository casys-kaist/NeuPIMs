# NeuPIMs Memory Instrumentation and Baseline Characterization

## Summary

- Simulator stabilized for build and baseline execution.
- Memory lifecycle instrumentation added around `MemoryAccess`.
- Aggregate `MemoryProfiler` implemented for low-overhead research metrics.
- Reproducible experiment workflow created with baseline scripts and documentation.

## Architecture

MemoryAccess lifecycle:

```text
creation
  -> DRAM admission
  -> DRAM completion
  -> MemoryProfiler aggregation
```

`MemoryProfiler` observes completed requests after `dram_finish_cycle` is assigned. It aggregates
latency, queue wait, service time, request type, and SA/PIM execution-path counters.

## First Measurement

Workload:

```text
Tiny-1H-128E
```

Request:

```text
seq_len=1
```

Results:

- total latency: 35 cycles
- queue wait: 3 cycles
- DRAM service: 32 cycles

Observation:

DRAM service dominates latency in this baseline checkpoint.

Known limitation:

NeuPIMS COMP transaction is unsupported in the NewtonSim path. This checkpoint does not attempt to
fix that limitation.
