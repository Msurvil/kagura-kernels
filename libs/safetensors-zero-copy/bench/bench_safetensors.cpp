// SPDX-License-Identifier: MIT
#include "fixture.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace safetensors;

namespace {
template<class Function>
double median_seconds(std::size_t iterations, Function operation, std::uint64_t& checksum) {
    using Clock = std::chrono::steady_clock;
    checksum += operation();
    std::array<double, 7> samples{};
    for (auto& duration : samples) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) checksum += operation();
        const auto elapsed = std::chrono::duration<double>(Clock::now() - start);
        duration = elapsed.count() / static_cast<double>(iterations);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void measure(std::size_t count, std::uint64_t& checksum) {
    fixture::Builder builder;
    builder.metadata("format", "synthetic");
    for (std::size_t i = 0; i < count; ++i) {
        builder.tensor("layer." + std::to_string(i) + ".weight", static_cast<DType>(i % 15), {4, 32});
    }
    const auto bytes = builder.finish();
    const auto reference = parse(bytes);
    const auto& view = std::get<FileView>(reference);
    if (view.tensors().size() != count) throw std::runtime_error("invalid fixture");
    std::array<ByteRange, 128> requests;
    for (std::size_t i = 0; i < requests.size(); ++i)
        requests[i] = view.tensors()[(137 * i) % count].file_range;

    const double parse_time = median_seconds(60000 / count, [&] {
        const auto result = parse(bytes);
        return std::get<FileView>(result).tensors().size();
    }, checksum);
    const double plan_time = median_seconds(1500, [&] {
        const auto result = plan_reads(requests, bytes.size(), {4096, 64 * 1024});
        const auto& plan = std::get<ReadPlan>(result);
        return plan.stats.io_bytes + plan.slices.size();
    }, checksum);
    const auto header = view.payload_offset() - 8;
    std::cout << count << '\t' << header << '\t' << parse_time * 1e6 << '\t'
              << static_cast<double>(header) / (1e6 * parse_time) << '\t'
              << static_cast<double>(count) / (1e6 * parse_time) << '\t' << plan_time * 1e6 << '\n';
}
} // namespace

int main() {
    std::uint64_t checksum = 0;
    std::cout << "tensors\theader B\tus/parse\tMB/s\tMtensor/s\tus/batch (128)\n"
              << std::fixed << std::setprecision(2);
    for (const auto count : {500u, 2000u, 10000u}) measure(count, checksum);
    std::cout << "checksum " << checksum << '\n';
}
