#include "masked_combiner/combiner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

struct Result {
    double milliseconds{};
    float checksum{};
};

Result run_case(std::size_t tokens, std::size_t dimension, int masked_percent,
                bool scalar, std::size_t repetitions) {
    constexpr std::size_t experts = 6;
    std::vector<float> base(tokens * dimension);
    std::vector<float> output(tokens * dimension);
    std::vector<std::vector<float>> rows(experts, std::vector<float>(tokens * dimension));
    std::array<const float*, experts> row_pointers{};
    std::array<masked_combiner::slot_id_t, experts> slots{};
    std::array<float, experts> weights{};
    const std::size_t masked_count =
        (experts * static_cast<std::size_t>(masked_percent) + 50u) / 100u;
    for (std::size_t k = 0; k < experts; ++k) {
        const bool masked = k < masked_count;
        slots[k] = masked ? -static_cast<masked_combiner::slot_id_t>(k + 1)
                          : static_cast<masked_combiner::slot_id_t>(k);
        weights[k] = 0.02f * static_cast<float>(k + 1);
        row_pointers[k] = rows[k].data();
        for (std::size_t i = 0; i < rows[k].size(); ++i) {
            rows[k][i] = static_cast<float>((i + 17 * k) % 101) * 0.001f;
        }
    }
    for (std::size_t i = 0; i < base.size(); ++i) {
        base[i] = static_cast<float>((i * 13) % 97) * 0.001f;
    }

    volatile float checksum = 0.0f;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t repeat = 0; repeat < repetitions; ++repeat) {
        for (std::size_t token = 0; token < tokens; ++token) {
            const float* token_base = base.data() + token * dimension;
            float* token_output = output.data() + token * dimension;
            std::array<const float*, experts> token_rows{};
            for (std::size_t k = 0; k < experts; ++k) token_rows[k] = row_pointers[k] + token * dimension;
            if (scalar) {
                masked_combiner::combine_fp32_scalar(token_base, slots.data(), weights.data(),
                                                     token_rows.data(), experts, dimension,
                                                     token_output);
            } else {
                masked_combiner::combine_fp32(token_base, slots.data(), weights.data(),
                                              token_rows.data(), experts, dimension,
                                              token_output);
            }
            checksum += token_output[(token + repeat) % dimension];
        }
    }
    const auto stop = std::chrono::steady_clock::now();
    return {std::chrono::duration<double, std::milli>(stop - start).count(), checksum};
}

}  // namespace

int main() {
    constexpr std::array<std::size_t, 3> dimensions{2048, 4096, 5120};
    constexpr std::array<int, 3> masks{0, 50, 85};
    std::printf("masked-combine benchmark, K=6, FP32 rows\n");
    std::printf("D,M,mask,AVX2 GB/s,AVX2 us/token,scalar GB/s,speedup,checksum\n");
    for (const std::size_t dimension : dimensions) {
        for (std::size_t tokens = 1; tokens <= 8; ++tokens) {
            for (const int mask : masks) {
                const std::size_t repetitions = std::max<std::size_t>(4, 160 / tokens);
                const Result avx = run_case(tokens, dimension, mask, false, repetitions);
                const Result scalar = run_case(tokens, dimension, mask, true, repetitions);
                const double bytes = static_cast<double>(tokens * dimension * sizeof(float) * repetitions);
                const double avx_seconds = avx.milliseconds / 1000.0;
                const double scalar_seconds = scalar.milliseconds / 1000.0;
                const double avx_gbps = bytes / avx_seconds / 1.0e9;
                const double scalar_gbps = bytes / scalar_seconds / 1.0e9;
                const double us_per_token = avx.milliseconds * 1000.0 /
                                            static_cast<double>(tokens * repetitions);
                std::printf("%zu,%zu,%d,%.2f,%.2f,%.2f,%.2fx,%.5f\n", dimension, tokens,
                            mask, avx_gbps, us_per_token, scalar_gbps,
                            scalar.milliseconds / avx.milliseconds, avx.checksum);
            }
        }
    }
    return 0;
}
