#include "TraceLogger.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

TraceLogger &TraceLogger::instance() {
    static TraceLogger logger;
    return logger;
}

void TraceLogger::initialize(const SimulationConfig &config) {
    _log_dir = config.log_dir;
    _enabled = !config.log_dir.empty();
    _initialized = true;
    if (_enabled) {
        std::error_code ec;
        std::filesystem::create_directories(_log_dir, ec);
    }
}

void TraceLogger::set_enabled(bool enabled) { _enabled = enabled; }

void TraceLogger::ensure_initialized() {
    if (!_initialized) initialize(Config::global_config);
}

void TraceLogger::record_instruction_issue(uint64_t cycle, uint32_t core_id, bool pim,
                                            const std::string &queue, const Instruction &inst,
                                            uint32_t queue_depth) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _queue_depth_samples++;
    _queue_depth_sum += queue_depth;
    if (_enabled) {
        std::ostringstream row;
        row << cycle << "," << core_id << "," << (pim ? "pim" : "sa") << "," << queue << ","
            << inst.id << "," << opcodeTypeString(inst.opcode) << "," << queue_depth << "\n";
        write_csv_line(_log_dir + "/instruction_issue.csv",
                       "cycle,core_id,domain,queue,inst_id,opcode,queue_depth",
                       row.str());
    }
}

void TraceLogger::record_instruction_complete(uint64_t cycle, uint32_t core_id, bool pim,
                                               const std::string &pipeline,
                                               const Instruction &inst) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    std::ostringstream row;
    row << cycle << "," << core_id << "," << (pim ? "pim" : "sa") << "," << pipeline << ","
        << inst.id << "," << opcodeTypeString(inst.opcode) << "\n";
    write_csv_line(_log_dir + "/instruction_complete.csv",
                   "cycle,core_id,domain,pipeline,inst_id,opcode", row.str());
}

void TraceLogger::record_memory_latency(uint64_t cycle, uint32_t core_id, uint32_t channel_id,
                                         const MemoryAccess &access, uint64_t latency) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _dram_latency_sum += latency;
    _dram_latency_count++;
    std::ostringstream row;
    row << cycle << "," << core_id << "," << channel_id << "," << access.id << ","
        << memAccessTypeString(access.req_type) << "," << latency << "\n";
    write_csv_line(_log_dir + "/memory_latency.csv",
                   "cycle,core_id,channel_id,access_id,req_type,latency", row.str());
}

void TraceLogger::record_queue_occupancy(uint64_t cycle, uint32_t core_id, const std::string &queue,
                                          uint32_t depth) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _queue_depth_samples++;
    _queue_depth_sum += depth;
    std::ostringstream row;
    row << cycle << "," << core_id << "," << queue << "," << depth << "\n";
    write_csv_line(_log_dir + "/queue_occupancy.csv", "cycle,core_id,queue,depth", row.str());
}

void TraceLogger::record_sram_utilization(uint64_t cycle, uint32_t core_id,
                                          const std::string &buffer, uint64_t used,
                                          uint64_t capacity) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _sram_samples++;
    _sram_occupancy_sum += used;
    std::ostringstream row;
    row << cycle << "," << core_id << "," << buffer << "," << used << "," << capacity
        << "\n";
    write_csv_line(_log_dir + "/sram_utilization.csv",
                   "cycle,core_id,buffer,used_bytes,capacity_bytes", row.str());
}

void TraceLogger::record_dram_bandwidth(uint64_t cycle, uint32_t channel_id, uint64_t bytes,
                                         double utilization) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _dram_bytes_completed += bytes;
    std::ostringstream row;
    row << cycle << "," << channel_id << "," << bytes << "," << utilization << "\n";
    write_csv_line(_log_dir + "/dram_bandwidth.csv", "cycle,channel_id,bytes,utilization", row.str());
}

void TraceLogger::record_pipeline_utilization(uint64_t cycle, uint32_t core_id,
                                              const std::string &pipeline, uint32_t occupied,
                                              uint32_t capacity) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _pipeline_samples++;
    _pipeline_busy_sum += occupied;
    std::ostringstream row;
    row << cycle << "," << core_id << "," << pipeline << "," << occupied << "," << capacity
        << "\n";
    write_csv_line(_log_dir + "/pipeline_utilization.csv",
                   "cycle,core_id,pipeline,occupied,capacity", row.str());
}

void TraceLogger::record_tensor_memory_event(uint64_t cycle, uint32_t tensor_id,
                                             uint64_t logical_offset,
                                             uint64_t physical_address, uint32_t channel,
                                             uint32_t bank, uint32_t row_id,
                                             const std::string &request_type) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    std::ostringstream row;
    row << cycle << "," << tensor_id << "," << logical_offset << "," << physical_address << ","
        << channel << "," << bank << "," << row_id << "," << request_type << "\n";
    write_csv_line(_log_dir + "/tensor_memory_events.csv",
                   "cycle,tensor,logical_offset,physical_address,channel,bank,row,request_type",
                   row.str());
}

void TraceLogger::record_pim_active_cycle(uint64_t cycle, uint32_t core_id) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _pim_active_cycles++;
}

void TraceLogger::record_gemv_compute_cycle(uint64_t cycle, uint32_t core_id) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _gemv_compute_cycles++;
}

void TraceLogger::record_bank_conflict(uint64_t cycle, uint32_t channel_id) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _bank_conflicts++;
}

void TraceLogger::record_row_buffer_hit(uint64_t cycle, uint32_t channel_id) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _row_buffer_hits++;
}

void TraceLogger::record_row_buffer_miss(uint64_t cycle, uint32_t channel_id) {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    _row_buffer_misses++;
}

void TraceLogger::flush() {
    ensure_initialized();
    if (!_enabled || !_initialized) return;
    std::ofstream summary(_log_dir + "/trace_summary.csv", std::ios::app);
    if (summary.is_open()) {
        summary << "metric,value\n";
        summary << "pim_active_cycles," << _pim_active_cycles << "\n";
        summary << "gemv_compute_cycles," << _gemv_compute_cycles << "\n";
        summary << "avg_queue_depth,"
                << (_queue_depth_samples > 0 ? (double)_queue_depth_sum / _queue_depth_samples
                                             : 0.0)
                << "\n";
        summary << "avg_sram_occupancy,"
                << (_sram_samples > 0 ? (double)_sram_occupancy_sum / _sram_samples : 0.0)
                << "\n";
        summary << "avg_pipeline_utilization,"
                << (_pipeline_samples > 0 ? (double)_pipeline_busy_sum / _pipeline_samples : 0.0)
                << "\n";
        summary << "avg_dram_latency,"
                << (_dram_latency_count > 0 ? (double)_dram_latency_sum / _dram_latency_count
                                            : 0.0)
                << "\n";
        summary << "bank_conflicts," << _bank_conflicts << "\n";
        summary << "row_buffer_hits," << _row_buffer_hits << "\n";
        summary << "row_buffer_misses," << _row_buffer_misses << "\n";
        summary << "dram_bytes_completed," << _dram_bytes_completed << "\n";
        summary.close();
    }
}

void TraceLogger::write_csv_line(const std::string &path, const std::string &header, const std::string &row) {
    std::ofstream file(path, std::ios::app);
    if (!file.is_open()) return;
    static std::unordered_map<std::string, bool> headers;
    if (headers.find(path) == headers.end()) {
        file << header << "\n";
        headers[path] = true;
    }
    file << row;
    file.close();
}
