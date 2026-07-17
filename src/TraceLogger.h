#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "Common.h"

class TraceLogger {
   public:
    static TraceLogger &instance();

    void initialize(const SimulationConfig &config);
    void set_enabled(bool enabled);

    void record_instruction_issue(uint64_t cycle, uint32_t core_id, bool pim, const std::string &queue,
                                  const Instruction &inst, uint32_t queue_depth);
    void record_instruction_complete(uint64_t cycle, uint32_t core_id, bool pim,
                                     const std::string &pipeline, const Instruction &inst);
    void record_memory_latency(uint64_t cycle, uint32_t core_id, uint32_t channel_id,
                               const MemoryAccess &access, uint64_t latency);
    void record_dram_request_admit(uint64_t cycle, uint32_t channel_id,
                                   const MemoryAccess &access);
    void record_dram_request_complete(uint64_t cycle, uint32_t channel_id,
                                      const MemoryAccess &access, uint64_t queue_wait_cycles,
                                      uint64_t dram_service_cycles,
                                      uint64_t total_memory_latency);
    void record_queue_occupancy(uint64_t cycle, uint32_t core_id, const std::string &queue,
                                uint32_t depth);
    void record_sram_utilization(uint64_t cycle, uint32_t core_id, const std::string &buffer,
                                 uint64_t used, uint64_t capacity);
    void record_dram_bandwidth(uint64_t cycle, uint32_t channel_id, uint64_t bytes,
                               double utilization);
    void record_pipeline_utilization(uint64_t cycle, uint32_t core_id, const std::string &pipeline,
                                      uint32_t occupied, uint32_t capacity);
    void record_tensor_memory_event(uint64_t cycle, uint32_t tensor_id, uint64_t logical_offset,
                                    uint64_t physical_address, uint32_t channel, uint32_t bank,
                                    uint32_t row, const std::string &request_type);

    void record_pim_active_cycle(uint64_t cycle, uint32_t core_id);
    void record_gemv_compute_cycle(uint64_t cycle, uint32_t core_id);
    void record_bank_conflict(uint64_t cycle, uint32_t channel_id);
    void record_row_buffer_hit(uint64_t cycle, uint32_t channel_id);
    void record_row_buffer_miss(uint64_t cycle, uint32_t channel_id);

    void flush();

   private:
    TraceLogger() = default;
    ~TraceLogger() = default;

    bool _enabled = false;
    bool _initialized = false;
    std::string _log_dir;

    uint64_t _pim_active_cycles = 0;
    uint64_t _total_core_cycles = 0;
    uint64_t _gemv_compute_cycles = 0;
    uint64_t _queue_depth_samples = 0;
    uint64_t _queue_depth_sum = 0;
    uint64_t _sram_samples = 0;
    uint64_t _sram_occupancy_sum = 0;
    uint64_t _pipeline_samples = 0;
    uint64_t _pipeline_busy_sum = 0;
    uint64_t _dram_latency_sum = 0;
    uint64_t _dram_latency_count = 0;
    uint64_t _bank_conflicts = 0;
    uint64_t _row_buffer_hits = 0;
    uint64_t _row_buffer_misses = 0;
    uint64_t _dram_bytes_admitted = 0;
    uint64_t _dram_bytes_completed = 0;
    uint64_t _last_observed_cycle = 0;

    struct DramChannelStat {
        uint64_t admitted_requests = 0;
        uint64_t completed_requests = 0;
        uint64_t read_requests = 0;
        uint64_t write_requests = 0;
        uint64_t pim_requests = 0;
        uint64_t bytes_admitted = 0;
        uint64_t bytes_completed = 0;
        uint64_t total_queue_wait_cycles = 0;
        uint64_t total_dram_service_cycles = 0;
        uint64_t total_memory_latency_cycles = 0;
        uint64_t max_memory_latency_cycles = 0;
        std::vector<uint64_t> latency_histogram;
    };

    std::vector<DramChannelStat> _dram_channel_stats;

    void ensure_initialized();
    void ensure_dram_channel(uint32_t channel_id);
    uint32_t latency_bin(uint64_t latency) const;
    void update_request_type_counts(DramChannelStat &stat, MemoryAccessType type);
    void write_csv_line(const std::string &path, const std::string &header, const std::string &row);
};
