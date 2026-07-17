# Baseline Results

## Experiment

Profiler infrastructure smoke test with the smallest workload that completes normally.

## Configuration

- Hardware config: `configs/systolic_ws_128x128_dev.json`
- Memory config: `configs/memory_configs/neupims.json`
- Model config: `configs/model_configs/gpt3-7B.json`
- System config: `configs/system_configs/sub-batch-off.json`
- Simulator binary: `/tmp/neupims-build/bin/Simulator`
- Output directory: `/tmp/neupims-baselines/20260717_155535_empty_trace_stabilized`

## Workload

Empty client trace:

```csv
seq_len,ch_idx
```

## Metrics

`memory_summary.csv`:

```csv
workload,total_requests,avg_latency,avg_queue_wait,avg_service_time,max_latency,read_requests,write_requests,pim_requests,sa_requests
GPT3-7B,0,0,0,0,0,0,0,0,0
```

Runtime:

```text
real 0.10
user 0.05
sys 0.00
```

## Observation

The profiler initializes, the simulator reaches normal shutdown, and
`results/memory_summary.csv` is generated with the expected schema. No memory requests are issued
for this workload. Raw TraceLogger event CSVs are disabled by default for this profiling baseline.

## Interpretation

This is an infrastructure baseline, not a performance baseline. It validates that the profiler
does not interfere with simulator startup/shutdown and that the experiment wrapper captures
configuration, stdout, runtime, and profiler output reproducibly.

The smallest non-empty PIM workload currently fails in an existing PIM-stage path before normal
completion, so memory-pressure baselines require resolving that simulator correctness blocker or
identifying a smaller non-PIM memory workload that completes.

## Next Experiment

Find or construct the smallest non-empty workload that completes normally and issues at least one
`MemoryAccess`. Use that run to validate nonzero latency, request distribution, and SA/PIM
classification before beginning bottleneck analysis.
