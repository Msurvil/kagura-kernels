#pragma once

#include "analysis.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace nvme_telemetry {

[[nodiscard]] std::string summary_csv(const Summary& summary);
[[nodiscard]] std::string summary_json(const Summary& summary);

using TraceBytes = std::vector<std::byte>;

[[nodiscard]] TraceBytes dump_trace(std::span<const IoRequestRecord> records);
// Malformed traces throw std::invalid_argument. Partial/failed records are preserved.
[[nodiscard]] std::vector<IoRequestRecord> load_trace(std::span<const std::byte> data);

void save_trace(const std::filesystem::path& path, std::span<const IoRequestRecord> records);
[[nodiscard]] std::vector<IoRequestRecord> load_trace_file(const std::filesystem::path& path);

} // namespace nvme_telemetry
