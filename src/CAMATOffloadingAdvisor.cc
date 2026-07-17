#include "CAMATOffloadingAdvisor.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

CAMATOffloadingAdvisor &CAMATOffloadingAdvisor::instance() {
    static CAMATOffloadingAdvisor advisor;
    return advisor;
}

void CAMATOffloadingAdvisor::initialize(const SimulationConfig &config) {
    _initialized = true;
    _output_dir = config.log_dir.empty() ? "results" : config.log_dir + "/results";
    _tensor_stats.clear();

    std::error_code ec;
    std::filesystem::create_directories(_output_dir, ec);
}

void CAMATOffloadingAdvisor::record(const MemoryAccess &access) {
    if (!_initialized) return;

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

    auto &stats = _tensor_stats[access.tensor_id];
    stats.requests++;
    stats.bytes += access.size;
    stats.latency_sum += latency;
    stats.queue_wait_sum += queue_wait;
    stats.service_sum += service_time;

    if (access.req_type == MemoryAccessType::READ) {
        stats.read_requests++;
    } else if (access.req_type == MemoryAccessType::WRITE) {
        stats.write_requests++;
    }

    if (access.stage_platform == StagePlatform::PIM || is_pim_request(access.req_type)) {
        stats.pim_requests++;
    } else if (access.stage_platform == StagePlatform::SA) {
        stats.sa_requests++;
    }
}

void CAMATOffloadingAdvisor::flush() const {
    if (!_initialized) return;

    std::error_code ec;
    std::filesystem::create_directories(_output_dir, ec);

    std::ofstream out(_output_dir + "/camat_offloading_decisions.csv");
    if (!out.is_open()) return;

    out << "Tensor,CPU_C_AMAT,PIM_C_AMAT,Speedup_Estimate,Decision,Reason\n";

    for (const auto &[tensor_id, stats] : _tensor_stats) {
        if (stats.requests == 0) continue;

        const double avg_latency = safe_div(stats.latency_sum, stats.requests);
        const double avg_queue_wait = safe_div(stats.queue_wait_sum, stats.requests);
        const double avg_service = safe_div(stats.service_sum, stats.requests);
        const double read_ratio = safe_div(stats.read_requests, stats.requests);
        const double memory_intensity = safe_div(stats.bytes, stats.requests);
        const double concurrency_benefit = avg_queue_wait / std::max(avg_latency, 1.0);
        const double compute_penalty = safe_div(stats.write_requests, stats.requests) * 0.25;

        const double cpu_camat = avg_latency;
        const double pim_camat = std::max(
            1.0, avg_service * 0.65 + avg_queue_wait * (1.0 - concurrency_benefit * 0.5));
        const double speedup = cpu_camat / std::max(pim_camat, 1.0);

        const double camat_improvement =
            std::max(0.0, (cpu_camat - pim_camat) / std::max(cpu_camat, 1.0));
        const double memory_score = std::min(1.0, memory_intensity / 64.0) * read_ratio;
        const double offload_score =
            camat_improvement + memory_score + concurrency_benefit - compute_penalty;

        const bool offload = pim_camat < cpu_camat && offload_score >= 0.75;

        std::ostringstream reason;
        if (offload) {
            reason << "High memory intensity and estimated C-AMAT reduction";
        } else {
            reason << "Estimated PIM benefit insufficient";
        }
        reason << "; memory_intensity=" << memory_intensity
               << "; concurrency_benefit=" << concurrency_benefit
               << "; offload_score=" << offload_score;

        out << tensor_name(tensor_id) << "," << cpu_camat << "," << pim_camat << ","
            << speedup << "," << (offload ? "OFFLOAD_TO_PIM" : "KEEP_ON_CPU") << ",\""
            << reason.str() << "\"\n";
    }
}

bool CAMATOffloadingAdvisor::is_pim_request(MemoryAccessType type) {
    return type == MemoryAccessType::GWRITE || type == MemoryAccessType::COMP ||
           type == MemoryAccessType::READRES || type == MemoryAccessType::P_HEADER ||
           type == MemoryAccessType::COMPS_READRES;
}

double CAMATOffloadingAdvisor::safe_div(uint64_t numerator, uint64_t denominator) {
    return denominator == 0 ? 0.0 : static_cast<double>(numerator) / denominator;
}

std::string CAMATOffloadingAdvisor::tensor_name(uint32_t tensor_id) {
    return "tensor_" + std::to_string(tensor_id);
}
