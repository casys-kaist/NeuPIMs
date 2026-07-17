#include "MemoryProfiler.h"

#include "CAMATOffloadingAdvisor.h"

#include <algorithm>
#include <filesystem>
#include <fstream>

MemoryProfiler &MemoryProfiler::instance() {
    static MemoryProfiler profiler;
    return profiler;
}

void MemoryProfiler::initialize(const SimulationConfig &config) {
    _initialized = true;
    _workload = config.model_name.empty() ? "unknown" : config.model_name;
    _output_dir = config.log_dir.empty() ? "results" : config.log_dir + "/results";
    _counters = Counters{};

    std::error_code ec;
    std::filesystem::create_directories(_output_dir, ec);
}

void MemoryProfiler::record(const MemoryAccess &access) {
    if (!_initialized) return;

    CAMATOffloadingAdvisor::instance().record(access);

    const uint64_t queue_wait =
        access.dram_enter_cycle >= access.start_cycle
            ? access.dram_enter_cycle - access.start_cycle
            : 0;
    const uint64_t service_time =
        access.dram_finish_cycle >= access.dram_enter_cycle
            ? access.dram_finish_cycle - access.dram_enter_cycle
            : 0;
    const uint64_t latency =
        access.dram_finish_cycle >= access.start_cycle
            ? access.dram_finish_cycle - access.start_cycle
            : 0;

    _counters.total_requests++;
    _counters.latency_sum += latency;
    _counters.queue_wait_sum += queue_wait;
    _counters.service_time_sum += service_time;
    _counters.max_latency = std::max(_counters.max_latency, latency);

    if (access.req_type == MemoryAccessType::READ) {
        _counters.read_requests++;
    } else if (access.req_type == MemoryAccessType::WRITE) {
        _counters.write_requests++;
    }

    if (access.stage_platform == StagePlatform::SA) {
        _counters.sa_requests++;
    } else if (access.stage_platform == StagePlatform::PIM || is_pim_request(access.req_type)) {
        _counters.pim_requests++;
    }

    if (_counters.total_requests == 1 || _counters.total_requests % _flush_interval == 0) {
        flush();
    }
}

void MemoryProfiler::flush() const {
    if (!_initialized) return;

    CAMATOffloadingAdvisor::instance().flush();

    std::error_code ec;
    std::filesystem::create_directories(_output_dir, ec);

    std::ofstream out(_output_dir + "/memory_summary.csv");
    if (!out.is_open()) return;

    const double total = static_cast<double>(_counters.total_requests);
    const double avg_latency = total > 0 ? _counters.latency_sum / total : 0.0;
    const double avg_queue_wait = total > 0 ? _counters.queue_wait_sum / total : 0.0;
    const double avg_service_time = total > 0 ? _counters.service_time_sum / total : 0.0;

    out << "workload,total_requests,avg_latency,avg_queue_wait,avg_service_time,max_latency,"
           "read_requests,write_requests,pim_requests,sa_requests\n";
    out << _workload << "," << _counters.total_requests << "," << avg_latency << ","
        << avg_queue_wait << "," << avg_service_time << "," << _counters.max_latency << ","
        << _counters.read_requests << "," << _counters.write_requests << ","
        << _counters.pim_requests << "," << _counters.sa_requests << "\n";
}

bool MemoryProfiler::is_pim_request(MemoryAccessType type) {
    return type == MemoryAccessType::GWRITE || type == MemoryAccessType::COMP ||
           type == MemoryAccessType::READRES || type == MemoryAccessType::P_HEADER ||
           type == MemoryAccessType::COMPS_READRES;
}
