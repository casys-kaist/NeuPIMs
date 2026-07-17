#pragma once

#include <cstdint>
#include <string>

#include "Common.h"

class CAMATOffloadingAdvisor {
   public:
    static CAMATOffloadingAdvisor &instance();

    void initialize(const SimulationConfig &config);
    void record(const MemoryAccess &access);
    void flush() const;

   private:
    CAMATOffloadingAdvisor() = default;

    struct TensorStats {
        uint64_t requests = 0;
        uint64_t bytes = 0;
        uint64_t latency_sum = 0;
        uint64_t queue_wait_sum = 0;
        uint64_t service_sum = 0;
        uint64_t read_requests = 0;
        uint64_t write_requests = 0;
        uint64_t pim_requests = 0;
        uint64_t sa_requests = 0;
    };

    bool _initialized = false;
    std::string _output_dir = "results";
    robin_hood::unordered_map<uint32_t, TensorStats> _tensor_stats;

    static bool is_pim_request(MemoryAccessType type);
    static double safe_div(uint64_t numerator, uint64_t denominator);
    static std::string tensor_name(uint32_t tensor_id);
};
