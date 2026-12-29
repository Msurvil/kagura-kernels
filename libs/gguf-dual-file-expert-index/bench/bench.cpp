// SPDX-License-Identifier: MIT
#include "../tests/fixture.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

namespace {

using namespace fixture;
using Clock = std::chrono::steady_clock;

template<class F>
double median_ns(F run) {
    std::array<double, 9> samples{};
    for (auto& elapsed : samples) {
        const auto start = Clock::now();
        run();
        elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int benchmark() {
    Config a, b;
    a.shape = b.shape = {40, 256, 64, 64};
    a.type = 8;   // Q8_0
    b.type = 39;  // MXFP4
    a.pattern = b.pattern = false;
    const auto high = make(a);
    const auto low = make(b);
    DualExpertIndex index;
    const auto build = [&] {
        auto error = index.build(high.blobs[0].data, low.blobs[0].data);
        if (error)
            throw std::runtime_error(std::string(error.detail));
    };
    build();
    const double build_ns = median_ns(build);
    if (index.entries().size() != 10240)
        throw std::runtime_error("unexpected table size");

    // Precompute 256 batches of 32, each with eight groups of four nearby
    // experts. Keep random-number generation and fixture writes out of timings.
    constexpr std::size_t batch_size = 32;
    std::array<Request, batch_size * 256> workload{};
    U32 state = 4351;
    for (std::size_t i = 0; i < workload.size(); i += 4) {
        state = state * 1664525U + 1013904223U;
        for (U32 j = 0; j < 4; ++j)
            workload[i + j] = {(state >> 16) % 40, (state >> 8) % 253 + j,
                               state & 1 ? PrecisionChoice::Core : PrecisionChoice::Tier};
    }

    U64 checksum = 0;
    constexpr unsigned repetitions = 128;
    const double lookup_ns = median_ns([&] {
        for (unsigned n = 0; n < repetitions; ++n) {
            for (auto request : workload) {
                const auto* entry = index.lookup(request.layer, request.expert);
                const auto& spans = entry->select(request.precision);
                checksum += spans.gate.file_offset + spans.up.byte_len + spans.down.file_offset;
            }
        }
    }) / (repetitions * workload.size());

    std::array<ReadSegment, 3 * batch_size> scratch{}, segments{};
    std::array<Scatter, 6 * batch_size> parts{};
    std::size_t reads = 0;
    const double plan_ns = median_ns([&] {
        reads = 0;
        for (std::size_t i = 0; i < workload.size(); i += batch_size) {
            auto batch = std::span(workload).subspan(i, batch_size);
            auto result = plan_reads(index, batch, scratch, segments, parts, {4096, 1024 * 1024});
            if (!result.ok())
                throw std::runtime_error("planning failed");
            reads += result.segment_count;
            checksum += segments[0].aligned_len + parts[result.scatter_count - 1].sub_offset;
        }
    }) / (workload.size() / batch_size);

    std::cout << std::fixed << std::setprecision(3)
              << "40 layers x 256 experts x 3 projections x 2 files = "
              << index.entries().size() * 6 << " slices (packed Q8_0 / MXFP4, 64 x 64)\n"
              << "Median build      " << build_ns / 1e6 << " ms\n"
              << "Lookup            " << lookup_ns << " ns/expert\n"
              << "4 KiB plan        " << plan_ns / 1000 << " us/batch of " << batch_size
              << " (" << plan_ns / batch_size << " ns/expert, "
              << static_cast<double>(reads) / 256 << " reads/batch)\n"
              << "Checksum          " << checksum << '\n';
    return 0;
}

} // namespace

int main() {
    try {
        return benchmark();
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
