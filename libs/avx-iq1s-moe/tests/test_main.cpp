// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "iq1s_moe/moe.hpp"
#include "simd_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace iq1s_moe;

void check(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

[[nodiscard]] std::vector<float> deterministic_values(std::size_t count, float phase) {
    std::vector<float> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        const float t = static_cast<float>((index * 37U + 11U) % 101U) / 101.0F;
        values[index] = 0.35F * std::sin(phase + static_cast<float>(index) * 0.017F) +
                        0.15F * std::cos(t * 6.28318530718F);
    }
    return values;
}

[[nodiscard]] double cosine_similarity(std::span<const float> left, std::span<const float> right) {
    double dot = 0.0;
    double left_norm = 0.0;
    double right_norm = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
        dot += static_cast<double>(left[index]) * right[index];
        left_norm += static_cast<double>(left[index]) * left[index];
        right_norm += static_cast<double>(right[index]) * right[index];
    }
    return dot / std::sqrt(left_norm * right_norm + 1.0e-30);
}

double minimum_cosine = 1.0;

void check_tokens(std::span<const float> reference, std::span<const float> actual,
                  std::size_t hidden) {
    check(reference.size() == actual.size(), "output size mismatch");
    for (std::size_t offset = 0; offset < actual.size(); offset += hidden) {
        const auto x = reference.subspan(offset, hidden);
        const auto y = actual.subspan(offset, hidden);
        if (std::all_of(x.begin(), x.end(), [](float v) { return v == 0.0F; })) {
            check(std::equal(x.begin(), x.end(), y.begin()), "empty route output");
            continue;
        }
        const double cosine = cosine_similarity(x, y);
        check(cosine >= 0.9995, "per-token cosine below 0.9995");
        minimum_cosine = std::min(minimum_cosine, cosine);
    }
}

void test_simd_grid_dots() {
    if (!cpu_has_avx2_fma()) {
        check(selected_simd_path() == SimdPath::Scalar, "scalar fallback");
        return;
    }
#if !defined(IQ1S_HAVE_AVXVNNI)
    check(selected_simd_path() == SimdPath::Avx2Fma, "build without VNNI");
#endif
    // Unit scales make every product an exact multiple of 1/8, with all
    // partial sums small enough to be exactly representable in FP32.
    Int8ActivationBlock activation{};
    activation.scale = 1.0F;
    std::array<float, kBlockWeights> input{}, decoded{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        const int value = static_cast<int>((i * 73U) % 255U) - 127;
        activation.values[i] = static_cast<std::int8_t>(value);
        input[i] = static_cast<float>(value);
        activation.sum += input[i];
    }
    for (std::size_t tag = 0; tag < 16U; ++tag) {
        for (std::size_t first = 0; first < kGridEntries; first += kGroupsPerBlock) {
            IQ1SBlock block{};
            block.d = fp32_to_fp16(1.0F);
            for (std::size_t group = 0; group < kGroupsPerBlock; ++group) {
                // Odd stride visits every index, mixing high bits within each word.
                const auto index = ((first + group) * 509U) % kGridEntries;
                block.qs[group] = static_cast<std::uint8_t>(index & 255U);
                auto &word = block.qh[group / 4U];
                word = static_cast<std::uint16_t>(word | (tag << 12U) |
                                                  ((index >> 8U) << (3U * (group % 4U))));
            }
            dequantize_iq1s_block(block, decoded);
            float expected = 0.0F;
            for (std::size_t i = 0; i < input.size(); ++i) expected += decoded[i] * input[i];
            check(dot_iq1s_avx2(&block, 1U, input.data()) == expected, "AVX2 grid dot");
#if defined(IQ1S_HAVE_AVXVNNI)
            if (selected_simd_path() == SimdPath::AvxVnni) {
                check(dot_iq1s_vnni(&block, 1U, &activation) == expected, "VNNI grid dot");
            }
#endif
        }
    }

    IQ1SBlock batched_block{};
    std::array<float, kBlockWeights * 5U> batched_input{};
    std::array<Int8ActivationBlock, 5> batched_activation{};
    std::array<const float *, 5> input_pointers{};
    std::array<const Int8ActivationBlock *, 5> activation_pointers{};
    std::array<float, 5> batched_avx2{};
    std::array<float, 5> expected{};
    for (std::size_t token = 0; token < 5U; ++token) {
        input_pointers[token] = batched_input.data() + token * kBlockWeights;
        activation_pointers[token] = &batched_activation[token];
        batched_activation[token].scale = 1.0F;
        for (std::size_t index = 0; index < kBlockWeights; ++index) {
            const int value = static_cast<int>((index * (19U + token) + token * 7U) % 255U) - 127;
            batched_input[token * kBlockWeights + index] = static_cast<float>(value);
            batched_activation[token].values[index] = static_cast<std::int8_t>(value);
            batched_activation[token].sum += static_cast<float>(value);
        }
        batched_block.d = fp32_to_fp16(1.0F);
        for (std::size_t group = 0; group < kGroupsPerBlock; ++group) {
            batched_block.qs[group] = static_cast<std::uint8_t>(group * 17U);
            batched_block.qh[group / 4U] = static_cast<std::uint16_t>(
                batched_block.qh[group / 4U] | ((group % 8U) << (3U * (group % 4U))));
        }
        expected[token] = dot_iq1s_avx2(&batched_block, 1U, input_pointers[token]);
    }
    dot_iq1s_avx2_multi(&batched_block, 1U, input_pointers.data(), input_pointers.size(),
                        batched_avx2.data());
    for (std::size_t token = 0; token < 5U; ++token) {
        check(batched_avx2[token] == expected[token], "AVX2 multi-token grid dot");
    }
#if defined(IQ1S_HAVE_AVXVNNI)
    if (selected_simd_path() == SimdPath::AvxVnni) {
        std::array<float, 5> batched_vnni{};
        dot_iq1s_vnni_multi(&batched_block, 1U, activation_pointers.data(), activation_pointers.size(),
                            batched_vnni.data());
        for (std::size_t token = 0; token < 5U; ++token) {
            check(batched_vnni[token] == expected[token], "VNNI multi-token grid dot");
        }
    }
#endif
}

void test_activation_edges() {
    std::array<float, 512> input{};
    input[256] = 127.0F;
    input[257] = -127.0F;
    input[258] = 0.5F;
    input[259] = -0.5F;
    input[260] = 3.0F;
    std::array<std::uint16_t, 512> bf16{};
    std::transform(input.begin(), input.end(), bf16.begin(), fp32_to_bf16);
    std::array<Int8ActivationBlock, 2> scalar{}, simd{}, converted{};
    quantize_activations(input, 2, 256, scalar, false);
    quantize_activations(input, 2, 256, simd, cpu_has_avx2_fma());
    quantize_activations_bf16(bf16, 2, 256, converted, cpu_has_avx2_fma());
    check(scalar[0].scale == 0.0F && scalar[0].sum == 0.0F, "zero activation");
    check(scalar[1].scale == 1.0F && scalar[1].sum == 3.0F &&
          scalar[1].values[2] == 1 && scalar[1].values[3] == -1, "activation rounding");
    for (const auto *blocks : {&simd, &converted}) {
        for (std::size_t i = 0; i < scalar.size(); ++i) {
            const auto &b = (*blocks)[i];
            check(b.values == scalar[i].values && b.scale == scalar[i].scale &&
                  b.sum == scalar[i].sum, "int8 FP32/BF16 agreement");
        }
    }
    quantize_activations(input, 1, 255, simd, false);
    quantize_activations_bf16(bf16, 3, 256, converted, false);
    check(simd[1].sum == 3.0F && converted[1].sum == 3.0F, "invalid shape leaves output intact");
    input[0] = std::numeric_limits<float>::min();
    quantize_activations(input, 1, 256, simd, cpu_has_avx2_fma());
    check(simd[0].values[0] == 127 && simd[0].sum == 127.0F, "small activation scale");
}

void test_layout_grid_and_activation() {
    static_assert(sizeof(IQ1SBlock) == 50);
    static_assert(alignof(IQ1SBlock) == 2);
    static_assert(sizeof(Int8ActivationBlock) % 32U == 0U);
    check(kStandardGrid.size() == 2048, "grid size");
    check(kStandardGrid[0][0] == -1 && kStandardGrid[0][7] == -1, "first grid vector");
    check(kStandardGrid[1][0] == 1 && kStandardGrid[1][7] == -1, "second grid vector");
    for (const GridVector &grid : kStandardGrid) {
        for (const std::int8_t value : grid) check(value >= -1 && value <= 1, "grid range");
    }
    const auto values = deterministic_values(512, 0.3F);
    std::array<Int8ActivationBlock, 2> blocks{};
    quantize_activations(values, 1, 512, blocks, cpu_has_avx2_fma());
    for (const auto &block : blocks) {
        check(std::isfinite(block.scale) && std::isfinite(block.sum), "activation metadata finite");
        for (const std::int8_t value : block.values) {
            const int integer = static_cast<int>(value);
            check(integer >= -127 && integer <= 127, "activation int8 range");
        }
    }
}

void test_fp16_bf16_and_dequantization() {
    check(fp32_to_fp16(std::numeric_limits<float>::infinity()) == 0x7C00U, "fp16 infinity");
    check(fp32_to_fp16(0x1.8p-25F) == 1U && fp32_to_fp16(0x1p-25F) == 0U, "fp16 underflow rounding");
    check(fp32_to_fp16(1.0F) == 0x3C00U, "fp16 one encoding");
    check(std::fabs(fp16_to_fp32(0x0001U) - 5.9604644775390625e-8F) < 1.0e-14F,
          "fp16 smallest subnormal");
    const std::array<float, 6> values{0.0F, 1.0F, -2.5F, 0.125F, 65504.0F, -0.0001F};
    for (const float value : values) check(std::isfinite(fp16_to_fp32(fp32_to_fp16(value))), "fp16 finite");
    check(fp32_to_bf16(1.0F) == 0x3F80U, "bf16 one");
    const auto source = deterministic_values(kBlockWeights * 2U, 0.3F);
    const auto blocks = quantize_iq1s(source);
    check(blocks.size() == 2U, "quantized block count");
    std::vector<float> restored(source.size());
    dequantize_iq1s(blocks, restored);
    for (float value : restored) check(std::isfinite(value), "dequantized finite");
}

void quantize_expert(ExpertWeights &expert, std::size_t hidden, std::size_t intermediate,
                     float phase) {
    auto gate = deterministic_values(hidden * intermediate, phase);
    auto up = deterministic_values(hidden * intermediate, phase + 0.4F);
    auto down = deterministic_values(hidden * intermediate, phase + 0.8F);
    expert.gate.quantize(gate);
    expert.up.quantize(up);
    expert.down.quantize(down);
}

void test_small_forward_and_routing() {
    constexpr std::size_t hidden = 256;
    constexpr std::size_t intermediate = 256;
    constexpr std::size_t tokens = 3;
    MoeModel model(hidden, intermediate, 2);
    for (std::size_t index = 0; index < 2U; ++index) {
        quantize_expert(model.expert(index), hidden, intermediate, 0.1F + static_cast<float>(index));
    }
    std::vector<float> storage(tokens * hidden + 1U);
    const std::vector<float> generated = deterministic_values(tokens * hidden, 0.9F);
    std::copy(generated.begin(), generated.end(), storage.begin() + 1);
    std::span<const float> input(storage.data() + 1, tokens * hidden);
    std::array<Route, tokens> routes{};
    routes[0].count = 1;
    routes[0].expert[0] = 0;
    routes[0].weight[0] = 1.0F;
    routes[1].count = 3;
    routes[1].expert[0] = 0;
    routes[1].expert[1] = 0;
    routes[1].expert[2] = 1;
    routes[1].weight[0] = 0.125F;
    routes[1].weight[1] = 0.125F;
    routes[1].weight[2] = 0.75F;
    routes[2].count = 0;

    MoeWorkspace workspace(tokens, hidden, intermediate, 2);
    std::vector<float> reference(tokens * hidden);
    std::vector<float> optimized(tokens * hidden);
    check(reference_moe_forward(model, input, tokens, routes, reference, workspace), "reference forward");
    check(gated_mlp_forward(model, input, tokens, routes, optimized, workspace), "optimized forward");
    const std::vector<float> explicit_result = explicit_moe_forward(model, input, tokens, routes);
    check(explicit_result.size() == optimized.size(), "explicit result size");
    check_tokens(reference, optimized, hidden);
    for (std::size_t index = 0; index < reference.size(); ++index) {
        check(std::fabs(reference[index] - explicit_result[index]) < 1.0e-5F, "reference versus explicit GEMM");
        check(std::isfinite(optimized[index]), "optimized finite");
    }
    for (std::size_t index = 2U * hidden; index < 3U * hidden; ++index) check(reference[index] == 0.0F, "empty route");

    std::vector<std::uint16_t> input_bf16(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) input_bf16[index] = fp32_to_bf16(input[index]);
    std::vector<float> bf16_result(tokens * hidden);
    check(gated_mlp_forward_bf16(model, input_bf16, tokens, routes, bf16_result, workspace), "bf16 forward");
    for (float value : bf16_result) check(std::isfinite(value), "bf16 finite");

    std::vector<float> converted(input.size());
    std::transform(input_bf16.begin(), input_bf16.end(), converted.begin(), bf16_to_fp32);
    check(reference_moe_forward(model, converted, tokens, routes, reference, workspace), "BF16 reference");
    check_tokens(reference, bf16_result, hidden);

    routes[0].expert[0] = 2;
    check(!gated_mlp_forward_bf16(model, input_bf16, tokens, routes, optimized, workspace),
          "BF16 invalid route rejected");
    check(!gated_mlp_forward(model, input, tokens, routes, optimized, workspace), "invalid route rejected");
    routes[0].count = static_cast<std::uint32_t>(kMaxTopK);
    for (std::size_t choice = 0; choice < kMaxTopK; ++choice) {
        routes[0].expert[choice] = 1;
        routes[0].weight[choice] = 0.125F;
    }
    check(gated_mlp_forward(model, input, tokens, routes, optimized, workspace), "maximum top-k accepted");
    routes[0].count = static_cast<std::uint32_t>(kMaxTopK + 1U);
    check(!gated_mlp_forward(model, input, tokens, routes, optimized, workspace), "top-k overflow rejected");
    check(explicit_moe_forward(model, input, tokens, routes).empty(), "explicit top-k overflow");
    routes[0].count = 1;
    routes[0].weight[0] = std::numeric_limits<float>::quiet_NaN();
    check(!gated_mlp_forward(model, input, tokens, routes, optimized, workspace), "NaN weight");
    routes[0].weight[0] = 1.0F;
    model.expert(1).down = QuantizedMatrix{};
    check(!gated_mlp_forward(model, input, tokens, routes, optimized, workspace), "invalid expert shape");
}

void test_shape_matrix_and_batch_sizes() {
    constexpr std::array<std::size_t, 3> hidden_sizes{512, 2048, 7168};
    constexpr std::array<std::size_t, 2> intermediate_sizes{512, 1536};
    for (const std::size_t hidden : hidden_sizes) {
        for (const std::size_t intermediate : intermediate_sizes) {
            MoeModel model(hidden, intermediate, 1);
            quantize_expert(model.expert(0), hidden, intermediate, 0.25F);
            for (std::size_t tokens = 1; tokens <= 5U; ++tokens) {
                const auto input = deterministic_values(tokens * hidden, 1.2F + static_cast<float>(tokens));
                std::vector<Route> routes(tokens);
                for (Route &route : routes) {
                    route.count = 1;
                    route.expert[0] = 0;
                    route.weight[0] = 1.0F;
                }
                MoeWorkspace workspace(tokens, hidden, intermediate, 1);
                std::vector<float> reference(tokens * hidden);
                std::vector<float> optimized(tokens * hidden);
                check(reference_moe_forward(model, input, tokens, routes, reference, workspace), "shape reference");
                check(gated_mlp_forward(model, input, tokens, routes, optimized, workspace), "shape optimized");
                check_tokens(reference, optimized, hidden);
                for (float value : optimized) check(std::isfinite(value), "shape finite");
            }
        }
    }
}

void test_thread_count_consistency() {
    constexpr std::size_t hidden = 512;
    constexpr std::size_t intermediate = 512;
    constexpr std::size_t tokens = 5;
    MoeModel model(hidden, intermediate, 2);
    quantize_expert(model.expert(0), hidden, intermediate, 0.1F);
    quantize_expert(model.expert(1), hidden, intermediate, 0.9F);
    const auto input = deterministic_values(tokens * hidden, 0.6F);
    std::vector<Route> routes(tokens);
    for (Route &route : routes) {
        route.count = 2;
        route.expert[0] = 0;
        route.expert[1] = 1;
        route.weight[0] = 0.4F;
        route.weight[1] = 0.6F;
    }
    std::vector<float> baseline(tokens * hidden);
    for (std::size_t threads : {1U, 2U, 4U}) {
        MoeWorkspace workspace(tokens, hidden, intermediate, threads);
        std::vector<float> output(tokens * hidden);
        check(workspace.thread_count() == threads, "requested thread count");
        check(gated_mlp_forward(model, input, tokens, routes, output, workspace), "threaded forward");
        if (threads == 1U) baseline = output;
        else check(baseline == output, "thread consistency");
        auto sparse = routes;
        sparse[1].count = 0;
        sparse[3].count = 0;
        for (std::size_t run = 0; run < 4; ++run) {
            const bool skip = run % 2U == 0U;
            check(gated_mlp_forward(model, input, tokens, skip ? sparse : routes, output, workspace),
                  "workspace reuse");
            for (std::size_t i = 0; i < output.size(); ++i) {
                const bool empty = skip && (i / hidden) % 2U == 1U;
                check(output[i] == (empty ? 0.0F : baseline[i]), "stale expert output");
            }
        }
    }
}

void test_multi_token_routing_and_threads() {
    constexpr std::size_t hidden = 512;
    constexpr std::size_t intermediate = 512;
    constexpr std::size_t tokens = 5;
    MoeModel model(hidden, intermediate, 4);
    for (std::size_t index = 0; index < model.expert_count(); ++index) {
        quantize_expert(model.expert(index), hidden, intermediate,
                        0.15F + static_cast<float>(index) * 0.73F);
    }
    const auto input = deterministic_values(tokens * hidden, 0.41F);
    std::array<Route, tokens> routes{};
    routes[0].count = 3;
    routes[0].expert[0] = 0;
    routes[0].expert[1] = 0;
    routes[0].expert[2] = 1;
    routes[0].weight[0] = 0.125F;
    routes[0].weight[1] = 0.375F;
    routes[0].weight[2] = 0.5F;
    routes[1].count = 1;
    routes[1].expert[0] = 2;
    routes[1].weight[0] = 1.0F;
    routes[2].count = 4;
    routes[2].expert[0] = 0;
    routes[2].expert[1] = 3;
    routes[2].expert[2] = 0;
    routes[2].expert[3] = 3;
    routes[2].weight[0] = 0.2F;
    routes[2].weight[1] = 0.3F;
    routes[2].weight[2] = 0.1F;
    routes[2].weight[3] = 0.4F;
    routes[3].count = 2;
    routes[3].expert[0] = 1;
    routes[3].expert[1] = 1;
    routes[3].weight[0] = 1.0F;
    routes[3].weight[1] = -1.0F;
    routes[4].count = 0;

    for (std::size_t active_tokens = 1; active_tokens <= tokens; ++active_tokens) {
        const std::span<const float> active_input(input.data(), active_tokens * hidden);
        const std::span<const Route> active_routes(routes.data(), active_tokens);
        MoeWorkspace reference_workspace(active_tokens, hidden, intermediate, 1);
        std::vector<float> reference(active_tokens * hidden);
        check(reference_moe_forward(model, active_input, active_tokens, active_routes, reference,
                                    reference_workspace),
              "multi-token reference forward");
        std::vector<float> baseline(active_tokens * hidden);
        for (const std::size_t threads : {1U, 2U, 4U, 8U}) {
            MoeWorkspace workspace(active_tokens, hidden, intermediate, threads);
            std::vector<float> actual(active_tokens * hidden);
            check(workspace.thread_count() == threads, "multi-token requested thread count");
            check(gated_mlp_forward(model, active_input, active_tokens, active_routes, actual,
                                    workspace),
                  "multi-token optimized forward");
            check_tokens(reference, actual, hidden);
            if (threads == 1U) {
                baseline = actual;
            } else {
                check(actual == baseline, "multi-token thread consistency");
            }
        }
        if (active_tokens >= 4U) {
            for (std::size_t index = 3U * hidden; index < 4U * hidden; ++index) {
                check(reference[index] == 0.0F, "cancelled route output");
            }
        }
        if (active_tokens == 5U) {
            for (std::size_t index = 4U * hidden; index < 5U * hidden; ++index) {
                check(reference[index] == 0.0F, "empty route output");
            }
        }
    }
}

void test_pool_generations() {
    using Counts = std::array<std::atomic<unsigned>, 37>;
    Counts counts{};
    MoeWorkspace workspace(1, 256, 256, 4);
    for (std::size_t i = 0; i < 512; ++i) {
        const std::size_t tasks = i % (counts.size() + 1U);
        workspace.parallel_for(tasks, [](void *context, std::size_t index) noexcept {
            (*static_cast<Counts *>(context))[index].fetch_add(1U, std::memory_order_relaxed);
        }, &counts);
        for (std::size_t j = 0; j < counts.size(); ++j) {
            check(counts[j].exchange(0U) == (j < tasks ? 1U : 0U), "pool lost or repeated a task");
        }
    }
}

} // namespace

int main() {
    try {
        test_layout_grid_and_activation();
        test_simd_grid_dots();
        test_activation_edges();
        test_pool_generations();
        test_fp16_bf16_and_dequantization();
        test_small_forward_and_routing();
        test_shape_matrix_and_batch_sizes();
        test_thread_count_consistency();
        test_multi_token_routing_and_threads();
        std::cout << "minimum per-token cosine=" << std::setprecision(12) << minimum_cosine << '\n';
        std::cout << "all iq1s_moe tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "test failure: " << error.what() << '\n';
        return 1;
    }
}
