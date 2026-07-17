# First Measurement

## Experiment

Find the smallest workload that creates actual `MemoryAccess` traffic and can be evaluated by the
new aggregate `MemoryProfiler`.

## Workload

One-token request:

```csv
seq_len,ch_idx
1,0
```

## Configuration

Temporary reduced model configuration:

```json
{
  "model_name": "Tiny-1H-128E",
  "model_params_b": 1,
  "model_vocab_size": 128,
  "model_n_layer": 1,
  "model_n_head": 1,
  "model_n_embd": 128,
  "n_tp": 1
}
```

Simulator configuration:

- Hardware: `configs/systolic_ws_128x128_dev.json`
- Memory: `configs/memory_configs/neupims.json`
- System: `configs/system_configs/sub-batch-off.json`
- Output: `/tmp/neupims-baselines/20260717_155645_tiny_one_token`

Command shape:

```bash
scripts/research/run_baseline.sh \
  --sim /tmp/neupims-build/bin/Simulator \
  --config configs/systolic_ws_128x128_dev.json \
  --mem-config configs/memory_configs/neupims.json \
  --cli-config /tmp/neupims-one-token.csv \
  --model-config /tmp/neupims-tiny-model.json \
  --sys-config configs/system_configs/sub-batch-off.json \
  --out-dir /tmp/neupims-baselines \
  --label tiny_one_token \
  --timeout 90
```

## Metrics

The run does not complete normally, but `MemoryProfiler` writes an aggregate checkpoint after the
first completed memory request:

```csv
workload,total_requests,avg_latency,avg_queue_wait,avg_service_time,max_latency,read_requests,write_requests,pim_requests,sa_requests
Tiny-1H-128E,1,35,3,32,35,1,0,0,1
```

Metrics:

- total requests: 1
- average latency: 35 cycles
- queue wait: 3 cycles
- DRAM service time: 32 cycles
- read/write distribution: 1 read, 0 writes
- PIM/SA distribution: 0 PIM, 1 SA

## Interpretation

For the single completed request, most observed latency is spent after DRAM admission:

```text
queue_wait      = 3 cycles
dram_service    = 32 cycles
total_latency   = 35 cycles
```

This suggests that, for the earliest SA-stage memory access in this tiny workload, service time
dominates the measured latency. This is not yet a general bottleneck conclusion because the run
aborts before completing the PIM stage and before producing a full-workload profile.

## Normal-Completion Status

No non-empty workload was found that both creates real memory requests and completes normally
without modifying simulator behavior. The tiny one-token workload reaches Stage B PIM execution and
aborts with:

```text
NeuPIMS does not support COMP transaction!
Exiting Abruptly - extern/NewtonSim/src/common.h:346
```

Therefore, the first valid normal-completion baseline remains the empty-trace infrastructure run.
The first meaningful nonzero measurement is a checkpoint before an existing PIM execution blocker.

## Next Step

Before bottleneck analysis, identify or construct a non-empty workload path that completes normally
without entering the unsupported COMP transaction path, or fix the existing PIM COMP support issue
as a simulator-correctness task.

