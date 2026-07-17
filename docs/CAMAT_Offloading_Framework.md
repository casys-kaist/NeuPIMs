# C-AMAT Guided CPU-PIM Offloading Framework

## Motivation

NeuPIMs now exposes memory lifecycle timing through `MemoryAccess` and aggregate profiling through
`MemoryProfiler`. The next research question is whether those measurements can guide task
offloading decisions between conventional execution and PIM execution.

The offloading framework is intentionally advisory. It does not change scheduling, DRAM timing, or
kernel placement. It estimates whether a tensor should be considered for PIM based on observed
memory behavior and writes a CSV for offline analysis.

## Architecture Flow

```text
Instruction
  -> MemoryAccess
       tensor_id
       start_cycle
  -> DRAM admission
       dram_enter_cycle
  -> DRAM completion
       dram_finish_cycle
  -> MemoryProfiler
       latency aggregation
  -> CAMATOffloadingAdvisor
       tensor-level C-AMAT estimate
       offload decision CSV
```

## Decision Algorithm

For each completed `MemoryAccess`, the advisor aggregates tensor-level counters:

- request count
- transferred bytes
- total latency
- queue wait
- DRAM service time
- read/write mix
- SA/PIM execution-path mix

The current latency model is:

```text
CPU_C_AMAT = avg_total_latency

PIM_C_AMAT = estimated DRAM service component
           + reduced queue component from potential locality/concurrency benefit
```

The offloading score is:

```text
OffloadScore =
  C-AMAT improvement
  + Memory intensity
  + Concurrency benefit
  - Compute intensity penalty
```

A tensor is recommended for PIM when:

```text
PIM_C_AMAT < CPU_C_AMAT
and
OffloadScore >= threshold
```

This follows the research principle:

- offload memory-intensive tensors when PIM reduces estimated C-AMAT
- prefer tensors with high read intensity and queue/concurrency benefit
- avoid offloading when the estimated benefit is small or write/compute pressure dominates

## Output

The advisor writes:

```text
results/camat_offloading_decisions.csv
```

CSV columns:

```text
Tensor,
CPU_C_AMAT,
PIM_C_AMAT,
Speedup_Estimate,
Decision,
Reason
```

Example:

```csv
Tensor,CPU_C_AMAT,PIM_C_AMAT,Speedup_Estimate,Decision,Reason
tensor_0,220,80,2.75,OFFLOAD_TO_PIM,"High memory intensity and estimated C-AMAT reduction"
```

## Example Interpretation

If a tensor has high average memory latency, many read requests, and a large service-time component,
the advisor can recommend PIM offload because PIM is expected to reduce effective memory access
time. If the estimated PIM C-AMAT is close to CPU C-AMAT, the tensor remains on CPU/GPU.

## Limitations

- The current module is advisory only; it does not perform runtime offloading.
- Tensor names are represented as `tensor_<id>` because the current `MemoryAccess` path carries a
  tensor ID, not a symbolic tensor name.
- CPU and PIM C-AMAT estimates are derived from simulator-observed memory timing and heuristic PIM
  benefit factors.
- Queue wait currently includes core/interconnect/admission effects, not only DRAM-controller queue
  delay.
- More precise C-AMAT modeling should integrate explicit bank conflicts, row-buffer hit rates,
  and compute intensity counters when those are exposed.

