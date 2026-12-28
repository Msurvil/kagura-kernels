// SPDX-License-Identifier: MIT
#include "fixture.hpp"

#include <gguf/planner.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

std::uint64_t checksum{};

template<class Operation>
double median_us(std::size_t iterations, Operation operation) {
    using Clock = std::chrono::steady_clock;
    for (unsigned i = 0; i < 5; ++i) checksum += operation();
    std::array<double, 7> samples{};
    for (auto& us : samples) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) checksum += operation();
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        us = elapsed.count() / static_cast<double>(iterations);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

fixture::Writer directory(std::size_t count) {
    fixture::Writer w(4096);
    w.key("general.architecture", gguf::ValueType::string);
    w.string("synthetic_moe");
    w.scalar("synthetic_moe.expert_count", gguf::ValueType::u32, std::uint32_t{32});
    constexpr std::array weights{"gate", "up", "down"};
    for (std::size_t i = 0; i < count; ++i) {
        std::string name = "blk.";
        name += std::to_string(i / 96);
        name += ".ffn_";
        name += weights[i % 3];
        name += ".";
        name += std::to_string(i / 3 % 32);
        name += ".weight";
        w.tensor(name, gguf::GgmlType::Q4_K, {4096, 2048});
    }
    w.finish(false); // Model the payload extent without allocating or touching it.
    return w;
}

void bench_parse(std::size_t count) {
    const auto w = directory(count);
    const auto latency = median_us(150000 / count, [&] {
        const auto index = gguf::parse_directory(w.bytes, w.file_size);
        if (!index || index.value.tensors().size() != count) std::abort();
        return index.value.tensors().back().file_offset;
    });
    const auto rate = 1e6 / latency;
    std::printf("%6zu tensors  %7zu B  %8.2f us/parse  %7.2f MiB/s  %5.2f M tensors/s\n",
                count, w.bytes.size(), latency, rate * static_cast<double>(w.bytes.size()) / 1048576,
                static_cast<double>(count) / latency);
}

void bench_plan() {
    const auto w = directory(2000);
    const auto index = gguf::parse_directory(w.bytes, w.file_size);
    if (!index) std::abort();
    std::vector<const gguf::Tensor*> requests;
    for (std::size_t layer = 0; layer < 8; ++layer)
        for (auto expert : {19u, 3u, 27u, 12u})
            for (std::size_t weight = 0; weight < 3; ++weight)
                requests.push_back(&index.value.tensors()[(layer * 32 + expert) * 3 + weight]);

    const gguf::PlanOptions options{4096, 4096, 16u << 20, 16};
    const auto latency = median_us(10000, [&] {
        const auto reads = gguf::plan_tensors(requests, options);
        if (!reads) std::abort();
        return reads.value.metrics().aligned_io_bytes + reads.value.metrics().io_ops;
    });
    const auto reads = gguf::plan_tensors(requests, options);
    const auto& stats = reads.value.metrics();
    std::printf("MoE: %zu tensors  %.1f MiB  %zu reads  %zu batches  %.2f us/plan\n",
                requests.size(), static_cast<double>(stats.aligned_io_bytes) / 1048576,
                stats.io_ops, reads.value.batch_count(), latency);
}

} // namespace

int main() {
    for (auto count : {500u, 2000u, 10000u}) bench_parse(count);
    bench_plan();
    std::printf("checksum %llu\n", static_cast<unsigned long long>(checksum));
}
