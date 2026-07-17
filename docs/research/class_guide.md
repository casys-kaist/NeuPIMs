# NeuPIMs Major Class Guide

## `Simulator`

Purpose: top-level owner of cores, scheduler, client, interconnect, and DRAM/PIM model.

Constructor: receives `SimulationConfig`, initializes clock periods, constructs `PIM`, `SimpleInterconnect`, `NeuPIMSystolicWS` cores, scheduler, and client.

Important members: `_cores`, `_icnt`, `_dram`, `_scheduler`, `_client`, `_core_cycles`, `_cycle_mask`, `_stage_stats`.

Algorithm: `cycle()` advances core, DRAM, and interconnect domains according to clock masks. Core cycles inject client requests, schedule tiles, execute cores, and collect finished tiles. Interconnect cycles move requests between cores and DRAM. DRAM cycles tick NewtonSim.

Interactions: `Scheduler` supplies tiles; `NeuPIMSCore` emits memory requests; `PIM` supplies responses; `Logger` writes summaries.

## `Client`

Purpose: converts CSV trace rows into inference requests and receives completions.

Important data: request queue, completed count, dataset path.

Algorithm: each cycle moves arrived requests into the simulator-visible queue and records returned responses.

Interaction: source/sink for `Scheduler`.

## `Scheduler`

Purpose: request batching, KV allocation, stage sequencing, operation-to-tile dispatch.

Important members: `_request_queue`, `_breq1`, `_breq2`, `_model_program1/2`, `_executable_tile_queue1/2`, `_active_operation_stats`, `_stage`.

Algorithm: allocate requests to channels, split into sub-batches, create `StageProgram`s, expose tile fronts, record tile completion, advance stages A-F.

Bottlenecks: hard-coded batch limits, coarse load-balancing, stage model limited to one logical layer in `StageProgram`.

## `StageProgram`

Purpose: builds one stage-specific operation DAG for either SA or PIM execution.

Constructor: receives `Model`, `BatchedRequest`, `StagePlatform`, and `Stage`, then immediately initializes the program.

Important members: `_op_map`, `_tensor_map`, `_executable_operations`, `_stage_platform`, `_stage`.

Algorithm: SA stages build projection/FFN/QKV ops depending on stage; PIM stages build `PIMGEMVSoftmax` followed by `PIMGEMVAdd`.

Interactions: exposes executable operations to `Scheduler`, updates operation state when tiles finish.

## `ModelProgram`

Purpose: older/full-model operation DAG builder. It can build end-to-end attention/FFN blocks or the current MHA-only path.

Important members: `_model`, `_breq`, `_op_map`, `_executable_operations`.

Algorithm: creates tensors and operations, uses tensor child edges to discover executable nodes.

Note: `StageProgram` is the active path in staged scheduling.

## `Operation`

Purpose: base class for all neural-network operations.

Important responsibilities: track inputs/outputs, generate tiles, maintain operation statistics, expose DAG children.

Interactions: concrete operations such as `MatMul`, `Add`, `Softmax`, `PIMGEMVSoftmax`, and `PIMGEMVAdd` implement shape inference and tile initialization.

## `PIMGEMVSoftmax`

Purpose: implements query-key GEMV in PIM followed by vector softmax.

Algorithm: for each request/head/chunk, emits PIM gwrite/header/comp/read-result commands, reserves SRAM read-result addresses, then emits `SOFTMAX` vector instructions.

Limitations: hard-coded bank count and row/gwrite address assumptions.

## `PIMGEMVAdd`

Purpose: implements logit-value GEMV in PIM followed by vector add/accumulation.

Algorithm: emits PIM commands over value cache rows and then `ADD` vector work over read results.

Limitations: configurable SRAM limit fix exists, but address decode and some command assumptions remain hard-coded.

## `NeuPIMSCore`

Purpose: core model with separate SA and PIM tile queues and SRAM spaces.

Important members: `_tiles`, `_pim_tiles`, SA/PIM load/store/execute queues, `_memory_request_queues1/2`, `_spad`, `_acc_spad`, `_pim_spad`, `_pim_acc_spad`.

Algorithm: `issue()` maps SA instructions to SA queues; `issue_pim()` maps PIM instructions to PIM queues. Completion depends on per-tile remaining load/compute/accum counters reaching zero.

## `NeuPIMSystolicWS`

Purpose: concrete core model with systolic weight-stationary compute and vector pipelines.

Algorithm: per cycle, retires systolic/vector instructions, decodes load/store/execute queues, issues memory requests, updates utilization counters, then checks tile completion.

Important methods: `ld_queue_cycle`, `pim_ld_queue_cycle`, `st_queue_cycle`, `pim_st_queue_cycle`, `issue_ex_inst`, `pim_issue_ex_inst`.

## `Sram`

Purpose: models SRAM allocation/fill/hit state for double-buffered scratchpads.

Important members: cache table per buffer and current size.

Algorithm: reserve entries with expected response counts, count down fills, and report hit only after all expected fills complete.

## `PIM` / `Dram`

Purpose: wrapper around NewtonSim DRAM/PIM timing model.

Constructor: creates `dramsim3::NewtonSim` from PIM config and initializes memory I/O stats.

Algorithm: accepts transactions when NewtonSim can accept them, ticks memory each DRAM cycle, exposes completed responses by channel, logs bandwidth and PIM cycles.

Limitations: high-level simulator does not yet expose row hit/conflict counters from NewtonSim.

## `SimpleInterconnect`

Purpose: queue-based transport between cores and memory channels.

Algorithm: routes memory accesses by destination node/channel, maintains separate SA/PIM memory request queues.

Limitations: buffer sizing and topology are simplified; BookSim integration is not active in the top-level constructor.

## `MemoryAccess`

Purpose: transaction object passed through core, interconnect, and DRAM.

Important fields: address, type, core, start cycle, buffer id, parent tile, stage platform.

Algorithms: `TransToMemoryAccess()` maps PIM instructions to transaction types; `from_instruction()` converts normal MOVIN/MOVOUT instructions into aligned READ/WRITE bursts.

Critical issue: `from_instruction()` currently synthesizes addresses, so it is not suitable for publication-grade locality analysis without correction.

