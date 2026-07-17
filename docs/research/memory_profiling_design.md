# Memory Profiling Design

## Motivation

NeuPIMs needs a lightweight memory profiling path that answers architecture research questions
without turning every experiment into raw trace analysis. Raw per-request traces are useful for
debugging, but publication experiments need stable aggregate metrics: latency breakdowns,
request distributions, and PIM-vs-SA memory behavior.

The profiler should observe completed memory requests, aggregate counters in memory, and emit CSV
summaries at the end of a run. It must not change scheduling, DRAM timing, interconnect behavior,
or PIM execution semantics.

## Design Decision

### Option A: Extend TraceLogger

Benefits:

- Reuses the existing singleton and CSV writing utilities.
- Minimizes the number of new classes.
- Easy to correlate with existing raw trace files.

Costs:

- `TraceLogger` is already responsible for raw event logging, queue occupancy, SRAM utilization,
  tensor address events, and DRAM traces.
- Adding aggregate research counters there increases coupling between debug traces and publication
  metrics.
- It becomes harder to disable expensive raw logging while keeping low-overhead summaries.
- The class will continue to grow into a mixed tracing, profiling, and statistics subsystem.

### Option B: Separate MemoryProfiler

Benefits:

- Keeps aggregate profiling independent from raw trace logging.
- Has lower expected runtime overhead because it updates counters only at memory completion.
- Provides a clean research-facing API: `record(access)`, `flush()`.
- Easier to extend with bank/channel/concurrency counters without bloating TraceLogger.
- Better upstream compatibility because the profiler is observational and isolated.

Costs:

- Adds one new component.
- Requires explicit initialization and flush integration.

Recommendation: use Option B. `TraceLogger` remains the raw-event/debug path. `MemoryProfiler`
becomes the lightweight publication-metric path.

## Architecture Diagram

```text
Instruction issue
  |
  v
MemoryAccess created
  start_cycle assigned
  |
  v
Core memory queue
  |
  v
Interconnect
  |
  v
PIM::push()
  dram_enter_cycle assigned
  |
  v
NewtonSim DRAM scheduling
  |
  v
PIM::pop()
  dram_finish_cycle assigned
  |
  +--> MemoryProfiler::record(memory_access)
  |
  v
Core response handling
```

## Data Flow

`MemoryAccess` carries timing and classification metadata:

- `start_cycle`: request creation at the core.
- `dram_enter_cycle`: accepted into the NewtonSim-backed DRAM model.
- `dram_finish_cycle`: response visible at the DRAM wrapper.
- `req_type`: read, write, or PIM command/result request.
- `stage_platform`: SA or PIM execution path.
- `dram_address`: physical address used for channel/bank attribution when available.

At completion, `MemoryProfiler` computes:

```text
total_latency = dram_finish_cycle - start_cycle
queue_wait    = dram_enter_cycle - start_cycle
service_time  = dram_finish_cycle - dram_enter_cycle
```

In the current implementation, `queue_wait` includes core queueing, interconnect delay, and DRAM
admission waiting. Future work should split this further by adding timestamps at core queue entry,
interconnect entry, and DRAM-controller enqueue.

## Metrics Definition

`results/memory_summary.csv` contains:

- `workload`: model/workload name from simulator configuration.
- `total_requests`: completed memory requests observed.
- `avg_latency`: average total memory latency.
- `avg_queue_wait`: average pre-DRAM-admission latency.
- `avg_service_time`: average DRAM service time after admission.
- `max_latency`: maximum observed total latency.
- `read_requests`: completed `READ` requests.
- `write_requests`: completed `WRITE` requests.
- `pim_requests`: completed PIM-related requests.
- `sa_requests`: completed requests from SA-stage tiles.

These metrics support:

- RQ1: where memory latency is spent.
- RQ2: how PIM execution changes request mix and latency.
- RQ3: how concurrency and channel pressure affect performance.

## Implementation Files Affected

New files:

- `src/MemoryProfiler.h`
- `src/MemoryProfiler.cc`

Integration files:

- `src/main.cc`: initialize profiler with simulation configuration.
- `src/Dram.cc`: record completed `MemoryAccess` after `dram_finish_cycle` is assigned.
- `src/Simulator.cc`: flush profiler at normal simulator shutdown.

No NewtonSim or scheduling files should be modified for the minimum viable profiler.

## Expected Overhead

Expected runtime overhead is low:

- One function call per completed memory request.
- Constant-time counter updates.
- No per-request file I/O.
- One CSV summary write at shutdown.

This is suitable for regular experiment runs. Raw traces should remain optional and should only be
enabled for debugging or validating a small run.

## Validation Methodology

1. Build the simulator.
2. Run an existing default workload.
3. Run a PIM GEMV workload.
4. Confirm `results/memory_summary.csv` is generated under the run log directory.
5. Confirm simulator output and completion behavior are unchanged.
6. Compare runtime with profiling enabled against a prior run with only raw TraceLogger changes.
7. Check metric sanity:
   - `total_requests = read_requests + write_requests + pim_requests` for classified requests.
   - `avg_latency >= avg_service_time`.
   - `max_latency >= avg_latency`.
   - PIM workload has nonzero `pim_requests` or PIM-stage requests when PIM commands complete.

