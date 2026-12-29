// SPDX-License-Identifier: MIT
#include "files.hpp"

#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>

namespace telemetry::detail {
namespace fs = std::filesystem;

void require_distinct(const fs::path& output, const fs::path& other) {
    if (fs::weakly_canonical(fs::absolute(output)) == fs::weakly_canonical(fs::absolute(other)) ||
        (fs::exists(output) && fs::exists(other) && fs::equivalent(output, other))) {
        throw std::invalid_argument("output path conflicts with another file: " + output.string());
    }
}

void publish(const fs::path& path, std::string_view text) {
    auto staging = path;
    staging += ".writing-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    if (!fs::create_directory(staging)) {
        throw std::runtime_error("snapshot staging directory already exists: " + staging.string());
    }
    const auto tmp = staging / "data";
    try {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(tmp, std::ios::binary);
        out << text;
        out.close();
        fs::rename(tmp, path);
        fs::remove(staging);
    } catch (...) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        fs::remove(staging, ignored);
        throw;
    }
}

} // namespace telemetry::detail
