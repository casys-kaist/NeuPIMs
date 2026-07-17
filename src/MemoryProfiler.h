#pragma once

#include <cstdint>
#include <string>

#include "Common.h"

class MemoryProfiler {
   public:
    static MemoryProfiler &instance();

    void initialize(const SimulationConfig &config);
    void record(const MemoryAccess &access);
    void flush() const;

   private:
    MemoryProfiler() = default;

    struct Counters {
        uint64_t total_requests = 0;
        uint64_t latency_sum = 0;
        uint64_t queue_wait_sum = 0;
        uint64_t service_time_sum = 0;
        uint64_t max_latency = 0;
        uint64_t read_requests = 0;
        uint64_t write_requests = 0;
        uint64_t pim_requests = 0;
        uint64_t sa_requests = 0;
    };

    bool _initialized = false;
    std::string _workload = "unknown";
    std::string _output_dir = "results";
    uint64_t _flush_interval = 65536;
    Counters _counters;

    static bool is_pim_request(MemoryAccessType type);
};
