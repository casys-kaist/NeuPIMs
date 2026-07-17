# NeuPIMs Architecture and GEMV Audit

This document captures the current simulator architecture and the main research-platform gaps observed in the source tree. It is intentionally written as an architecture review, not a cosmetic cleanup list.

## End-to-End Architecture

```text
brun.sh
  |
  v
main.cc
  |  parse configs, initialize global SimulationConfig, allocators, Model
  v
Simulator
  |  owns Client, Scheduler, NeuPIMSCore instances, Interconnect, PIM DRAM
  v
Client trace loader
  |  request-traces/*.csv -> InferRequest
  v
Scheduler / StageProgram
  |  batches requests, builds SA/PIM operation DAGs, emits Tile queues
  v
Tile
  |  deque<Instruction>, counters for remaining loads/compute/stores
  v
NeuPIMSCore / NeuPIMSystolicWS
  |  SA queues + PIM queues, SRAM models, vector/systolic pipelines
  v
MemoryAccess
  |  READ/WRITE/GWRITE/COMP/READRES/P_HEADER requests
  v
SimpleInterconnect
  |  per-core and per-channel queues, SA/PIM request separation
  v
PIM DRAM wrapper
  |  NewtonSim transaction API, DRAM/PIM timing and stats
  v
Statistics
  |  operation logs, memory I/O logs, NPU utilization, stage summary
```

## Stage Responsibilities

| Stage | Purpose | Inputs | Outputs | Key data structures | Bottlenecks |
|---|---|---|---|---|---|
| Trace/Client | Reads request arrivals and token lengths. | CSV trace path from `request_dataset_path`. | `InferRequest` objects. | `Client`, `InferRequest`, request queue. | `Client::cycle()` injects all available arrivals with a `while`, creating bursty scheduler pressure. |
| Model/Program | Creates executable operation DAGs. | `Model`, `BatchedRequest`, global config. | `Operation` nodes and tensor edges. | `StageProgram`, `ModelProgram`, `BTensor`, `_op_map`, `_executable_operations`. | One-layer stage model and artificial query tensors weaken end-to-end fidelity. |
| Scheduler | Batches requests, creates SA/PIM programs, issues ready tiles. | `InferRequest`, stage state, operation DAGs. | Tile queues for SA and PIM paths. | `_breq1/_breq2`, `_executable_tile_queue1/2`, `_active_operation_stats`. | Static max batch/active request limits, simplistic sub-batch partitioning, no queue occupancy counters. |
| Tile | Atomic execution unit. | Operation-specific initialized instructions. | Instruction streams consumed by a core. | `Tile`, `Instruction`, `TileStat`. | Tile granularity is fixed by operation code; barrier support exists but is shallow. |
| NeuPIMSCore | Executes SA and PIM-side instruction streams. | Tiles from scheduler, memory responses. | Memory requests, finished tiles, core stats. | SA/PIM ld/st/ex queues, `_compute_pipeline`, `_vector_pipelines`, SRAM objects. | `can_issue_pim()` allows one PIM tile per core; PIM and SA share vector pipelines; no backpressure metric. |
| MemoryAccess | Converts instructions to memory transactions. | `Instruction`, request size, stage platform. | NewtonSim transactions. | `MemoryAccess`, `MemoryAccessType`. | Normal READ/WRITE path currently synthesizes addresses from a static counter instead of true tensor addresses. |
| Interconnect | Moves requests/responses between cores and DRAM. | Core queues and DRAM response queues. | DRAM pushes and core responses. | `SimpleInterconnect` queues. | Buffer sizes and topology are hard-coded/simple; BookSim path is disabled. |
| DRAM/PIM | Models memory timing and PIM command execution. | `MemoryAccess` transactions. | Completed responses. | `PIM`, `dramsim3::NewtonSim`. | Bank conflicts/row hits are not exposed to top-level stats; PIM command queue size has constants. |
| Statistics | Logs per-stage/operation/memory utilization. | Tile, operation, DRAM, core counters. | TSV-like log files in `log_dir`. | `OperationStat`, `MemoryIOStat`, `NPUStat`, `_summary.tsv`. | Existing stats are sparse, sometimes divide by zero, and do not include queue latency/utilization. |

## GEMV Execution Call Graph

The successful run path is the `simple` scheduler path. The `neupims` scheduler class currently asserts in `NeuPIMScheduler::cycle()`.

```text
brun.sh
  cd build; make
  ./build/bin/Simulator --config ... --mem_config ... --cli_config ...

main()
  CommandLineParser::parse()
  initialize_config()
  initialize_memory_config()
  initialize_client_config()
  initialize_model_config()
  initialize_system_config()
  Operation::initialize()
  Simulator::Simulator()
    PIM::PIM()
      dramsim3::NewtonSim(...)
    SimpleInterconnect::SimpleInterconnect()
    NeuPIMSystolicWS::NeuPIMSystolicWS()
    OrcaScheduler::OrcaScheduler()
    Client::Client()
  Model::Model()
  ActAlloc::init()
  KVCacheAlloc::init()
  Simulator::launch_model()
  Simulator::run()
    Scheduler::launch()
    Simulator::cycle()
      Client::pop_request()
      Scheduler::add_request()
      Scheduler::cycle()
        Scheduler::init_batches()
          Scheduler::allocate_requests()
          Scheduler::group_sub_batches()
        Scheduler::make_program()
          StageProgram::StageProgram(SA)
            StageProgram::init_SA_program()
              projection_block()/ffn1_block()/qkv_gen_block()
          StageProgram::StageProgram(PIM)
            StageProgram::init_PIM_program()
              PIMGEMVSoftmax::get_outputs()
                PIMGEMVSoftmax::initialize_tiles()
                  PIMGEMVSoftmax::initialize_instructions()
                    creates PIM_GWRITE, PIM_HEADER, PIM_COMP, PIM_READRES
                    creates SOFTMAX vector instruction
              PIMGEMVAdd::get_outputs()
                PIMGEMVAdd::initialize_tiles()
                  PIMGEMVAdd::initialize_instructions()
                    creates PIM_GWRITE, PIM_HEADER, PIM_COMP, PIM_READRES
                    creates ADD vector instruction
        Scheduler::refresh_status1/2()
      Simulator issues tiles:
        NeuPIMSCore::issue() for SA
        NeuPIMSCore::issue_pim() for PIM
      NeuPIMSystolicWS::cycle()
        ld_queue_cycle()/st_queue_cycle()/ex_queue_cycle()
        pim_ld_queue_cycle()/pim_st_queue_cycle()/pim_ex_queue_cycle()
          TransToMemoryAccess()
          push_memory_request1/2()
      SimpleInterconnect::push()/cycle()
      PIM::push()
        NewtonSim::AddTransaction()
      PIM::cycle()
        NewtonSim::ClockTick()
      PIM::top()/pop()
      NeuPIMSCore::push_memory_response()
      Scheduler::finish_tile()
      Scheduler::finish_operation()
      Scheduler::refresh_stage()
  "Simulation Finished"
```

Key execution markers:

- GEMV starts in `StageProgram::init_PIM_program()` when `PIMGEMVSoftmax` is constructed and its tiles become executable.
- Softmax executes as `Opcode::SOFTMAX` inserted by `PIMGEMVSoftmax::initialize_instructions()` and issued by `NeuPIMSystolicWS::pim_ex_queue_cycle()`.
- Add executes as `Opcode::ADD` inserted by `PIMGEMVAdd::initialize_instructions()` and issued by `pim_ex_queue_cycle()`.
- PIM instructions are created in `PIMGEMVSoftmax.cc` and `PIMGEMVAdd.cc`.
- Memory requests are issued in `NeuPIMSystolicWS::ld_queue_cycle()`, `pim_ld_queue_cycle()`, `st_queue_cycle()`, and `pim_st_queue_cycle()`.

## Highest-Impact Limitations

1. Real address fidelity is weak for normal memory operations. `MemoryAccess::from_instruction()` ignores instruction source addresses and generates synthetic addresses, which undermines row-buffer, bank-conflict, and locality claims.
   - Expected effect of fixing: correctness and publication value high; performance numbers may change substantially.
   - Risk: medium, because tensors and allocators must agree on address layout.

2. `NeuPIMScheduler::cycle()` is dead due to `assert(0)`.
   - Expected effect of fixing: enables evaluating the named NeuPIM scheduler instead of the `OrcaScheduler` alias path.
   - Risk: low to medium.

3. PIM operation builders have hard-coded bank/channel assumptions (`banks_per_channel = 32`, row `0`, synthetic gwrite addresses).
   - Expected effect of fixing: higher architectural fidelity for HBM/PIM scaling studies.
   - Risk: medium.

4. Query generation is artificial in stage-level PIM (`q_len` forced to 1 and query tensor fabricated).
   - Expected effect of fixing: enables prefill/decode and prompt-length studies.
   - Risk: high, because it changes model semantics.

5. Statistics are not sufficient for bottleneck attribution.
   - Needed counters: queue occupancy, issue/completion timestamps, DRAM latency, bank conflicts, row hits, PIM/vector utilization, SRAM occupancy.
   - Risk: low if added as optional CSV logging.

6. Sub-batch scheduling uses coarse static partitioning by request order unless DP is manually selected in code.
   - Expected speedup from better load balancing: 1.05x-1.4x depending on sequence length skew.
   - Risk: low.

7. Interconnect is a simplified queue fabric; BookSim support is stubbed out.
   - Expected effect: publication-grade NoC sensitivity becomes possible.
   - Risk: medium.

8. Multiple `assert(0)` and `exit(-1)` calls terminate experiments instead of reporting recoverable configuration/modeling errors.
   - Expected effect: better sweep automation and reproducibility.
   - Risk: low.

9. Singleton allocators leak by design and are not reset between runs.
   - Expected effect: safe multi-run experiments in one process.
   - Risk: low.

10. Operation stats can divide by zero when total cycles or compute cycles are zero.
    - Expected effect: robust logs for skipped or tiny tiles.
    - Risk: low.

## Optimization Opportunities

| Opportunity | Mechanism | Expected speedup | Research value |
|---|---|---:|---|
| Dynamic sub-batch partitioning | Use latency-aware bin packing per stage/channel. | 1.05x-1.4x | High |
| PIM command coalescing | Combine adjacent COMP/READRES where NewtonSim supports it. | 1.1x-1.3x | High |
| Address-aware KV placement | Place K/V pages to reduce bank conflicts and balance channels. | 1.1x-1.6x | Very high |
| Queue backpressure-aware issue | Avoid issuing tiles that will immediately block DRAM/interconnect. | 1.05x-1.25x | Medium |
| Vector/PIM overlap model | Separate PIM vector pipelines or model shared resource arbitration explicitly. | accuracy improvement, possible 1.05x | High |
| Reuse logits/read results in SRAM | Avoid duplicate PIM READRES/Add memory movements. | 1.05x-1.2x | Medium |
| Restore BookSim interconnect | Evaluate NoC pressure under multi-core/channel scaling. | workload-dependent | High |
| Multi-PIM-tile issue per core | Replace `can_issue_pim() == _pim_tiles.empty()` with resource-aware capacity. | 1.1x-2.0x | High |

## Instrumentation Plan

Before modifying code, the cleanest instrumentation path is:

1. Add an optional `TraceLogger` controlled by config or environment (`NEUPIMS_TRACE=1`).
2. Emit CSV files under `log_dir/csv/`.
3. Keep logging off by default.
4. Add stable event schemas:
   - `instruction_events.csv`: cycle, core, platform, op, tile, instruction, event(issue|complete), opcode, size.
   - `memory_events.csv`: id, core, channel, platform, type, start_cycle, dram_enter_cycle, finish_cycle, latency, address, size.
   - `queue_occupancy.csv`: cycle, core, queue, occupancy.
   - `sram_occupancy.csv`: cycle, core, platform, buffer, bank, bytes_used.
   - `pipeline_utilization.csv`: cycle, core, systolic_busy, vector_busy_count, pim_tile_count, sa_tile_count.
   - `dram_bandwidth.csv`: cycle, channel, reads, writes, pim_reads, bandwidth.

Expected effect: high debug and publication value; low correctness risk if read-only counters are used. Performance risk is low when disabled and moderate when enabled.

## Research Directions

1. Address-aware KV cache placement for PIM attention.
   - Problem: sequence-length skew creates channel and bank imbalance.
   - Hypothesis: row/bank-aware KV placement improves PIM throughput.
   - Effort: medium.
   - Impact: 1.2x-1.6x.
   - Novelty: high if tied to transformer decoding.
   - Venue: MICRO/HPCA.

2. Backpressure-aware SA/PIM co-scheduling.
   - Problem: SA and PIM stages contend for memory/interconnect queues.
   - Hypothesis: issuing tiles based on queue pressure reduces stalls.
   - Effort: medium.
   - Impact: 1.1x-1.4x.
   - Novelty: medium-high.
   - Venue: HPCA/ASPLOS.

3. PIM command fusion for GEMV-Softmax-Attend.
   - Problem: PIM results return to vector pipelines between phases.
   - Hypothesis: fusing READRES/softmax/add windows reduces traffic.
   - Effort: high.
   - Impact: 1.2x-2.0x.
   - Novelty: high.
   - Venue: ISCA/MICRO.

4. Decode-phase load balancing under continuous batching.
   - Problem: static sub-batches leave cores/channels idle.
   - Hypothesis: online bin packing by predicted MHA latency improves tail latency.
   - Effort: low-medium.
   - Impact: 1.05x-1.4x and tail-latency reduction.
   - Novelty: medium.
   - Venue: SC/ASPLOS.

5. Bank-conflict-aware PIM instruction scheduling.
   - Problem: PIM commands serialize on hot rows/banks.
   - Hypothesis: reordering PIM_COMP/READRES by bank state improves bandwidth.
   - Effort: medium-high.
   - Impact: 1.1x-1.5x.
   - Novelty: high.
   - Venue: MICRO/HPCA.

6. Multi-granularity PIM tiling for long-context LLMs.
   - Problem: fixed page/tile granularity is suboptimal across context lengths.
   - Hypothesis: adaptive tile sizes reduce wasted commands and SRAM pressure.
   - Effort: medium.
   - Impact: 1.1x-1.7x.
   - Novelty: high.
   - Venue: ISCA/ASPLOS.

7. SRAM residency policies for decode attention.
   - Problem: logits and partial results are repeatedly moved.
   - Hypothesis: retaining selected intermediates in SRAM improves overlap.
   - Effort: medium.
   - Impact: 1.05x-1.25x.
   - Novelty: medium.
   - Venue: HPCA.

8. NoC-aware PIM scaling.
   - Problem: simple interconnect hides topology bottlenecks.
   - Hypothesis: topology-aware request routing changes optimal core/channel ratios.
   - Effort: high.
   - Impact: design insight more than direct speedup.
   - Novelty: medium-high.
   - Venue: SC/HPCA.

9. Prefill/decode unified PIM scheduling.
   - Problem: current PIM path assumes `q_len == 1`.
   - Hypothesis: hybrid SA/PIM prefill support improves end-to-end serving.
   - Effort: high.
   - Impact: workload-dependent, high for mixed traffic.
   - Novelty: high.
   - Venue: ASPLOS/ISCA.

10. Accuracy/performance co-design for quantized PIM attention.
    - Problem: precision is configured but not deeply modeled in PIM timing/traffic.
    - Hypothesis: PIM-friendly quantization reduces bandwidth without hurting quality.
    - Effort: high.
    - Impact: 1.2x-2.0x memory traffic reduction.
    - Novelty: high.
    - Venue: ISCA/MICRO/MLSys.

