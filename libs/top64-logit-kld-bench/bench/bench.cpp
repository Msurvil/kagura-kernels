// SPDX-License-Identifier: MIT
#include "top64/top64.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>

namespace {
using namespace top64;
constexpr std::uint32_t vocab = 131072;
constexpr std::size_t rows = 16;

// Report the median of five batches. The return value is consumed outside
// the timed region, including a warm-up pass through the same inputs.
template<class F>
double time_per_call(std::size_t count, F fn, double& checksum) {
    using Clock = std::chrono::steady_clock;
    for (std::size_t i = 0; i < rows; ++i) checksum += fn(i);
    std::array<double, 5> samples{};
    for (auto& sample : samples) {
        double sum = 0;
        const auto begin = Clock::now();
        for (std::size_t i = 0; i < count; ++i) sum += fn(i % rows);
        const auto elapsed = Clock::now() - begin;
        checksum += sum;
        sample = std::chrono::duration<double, std::nano>(elapsed).count() / static_cast<double>(count);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}
} // namespace

int main() {
    std::mt19937 rng(12);
    const auto sample = [&] { return static_cast<float>(rng() >> 8) * 0x1p-20f - 8.0f; };
    std::array<std::vector<float>, rows> inputs;
    TopKLogitArchive reference{vocab, 1, {}}, candidate{vocab, 2, {}};
    std::vector<float> other(vocab);
    for (auto& input : inputs) {
        input.resize(vocab);
        std::generate(input.begin(), input.end(), sample);
        for (std::size_t i = 0; i < vocab; ++i) other[i] = input[i] + 0.015625f * sample();
        reference.records.push_back(extract_topk_record(input, 7));
        candidate.records.push_back(extract_topk_record(other, 7));
    }
    const auto bytes = reference.serialize().size();
    std::cout << std::fixed << std::setprecision(3)
              << "V=" << vocab << ", rows=" << rows << ", median of 5 batches\n"
              << "archive compression: " << static_cast<double>(rows * vocab * sizeof(float)) /
                                             static_cast<double>(bytes)
              << "x (" << bytes << " bytes including header)\n";
    for (const auto backend : {Backend::Scalar, Backend::AVX2}) {
        if (backend == Backend::AVX2 && !avx2_available()) continue;
        double checksum = 0;
        const auto extract = time_per_call(32, [&](std::size_t i) {
            auto record = extract_topk_record(inputs[i], 7, backend);
            return record.log_sum_exp + record.tail_prob + record.logits.back();
        }, checksum);
        const auto compare = time_per_call(32768, [&](std::size_t i) {
            auto result = compare_sparse_records(reference.records[i], candidate.records[i],
                                                 vocab, -8.125f, backend);
            return result.kl + result.js + result.cosine_similarity + result.kl_upper;
        }, checksum);
        std::cout << (backend == Backend::Scalar ? "Scalar" : "AVX2 + FMA") << '\n'
                  << "  extract_topk_record: " << extract / 1000 << " us/token\n"
                  << "  compare_sparse_records: " << 1000 / compare << " M token-pairs/s, "
                  << compare << " ns/token\n  checksum: " << checksum << '\n';
    }
}
