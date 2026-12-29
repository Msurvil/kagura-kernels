// Copyright (c) 2026 Open Source Contributors
// SPDX-License-Identifier: MIT
#include "sm86_mxfp4_iq2xxs_dual_moe_cta.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool count_allocations = false;
std::size_t allocation_count = 0U;

void* allocate_for_test(std::size_t size) {
    if (void* pointer = std::malloc(size == 0U ? 1U : size); pointer != nullptr) {
        if (count_allocations) ++allocation_count;
        return pointer;
    }
    throw std::bad_alloc();
}

void release_for_test(void* pointer) noexcept { std::free(pointer); }

using sm86_moe::ExpertWeights;
using sm86_moe::MoeProblem;
using sm86_moe::Status;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<float> make_values(int count, float phase) {
    std::vector<float> values(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        const float x = static_cast<float>(index + 1);
        values[static_cast<std::size_t>(index)] = 0.7F * std::sin(0.071F * x + phase) +
                                                   0.3F * std::cos(0.013F * x - phase);
    }
    return values;
}

struct Fixture {
    int M;
    int H;
    int I;
    int N_core;
    std::vector<float> activations;
    std::vector<int> slots;
    std::vector<std::vector<std::uint8_t>> storage;
    std::vector<ExpertWeights> experts;
    std::vector<float> output;

    Fixture(int batch, int hidden, int intermediate, int core, int expert_count)
        : M(batch), H(hidden), I(intermediate), N_core(core),
          activations(make_values(batch * hidden, 0.17F)), slots(static_cast<std::size_t>(batch)),
          storage(static_cast<std::size_t>(expert_count)), experts(static_cast<std::size_t>(expert_count)),
          output(static_cast<std::size_t>(batch * intermediate), -1.0F) {
        for (int row = 0; row < M; ++row) {
            slots[static_cast<std::size_t>(row)] = row % expert_count;
        }
        for (int expert = 0; expert < expert_count; ++expert) {
            const bool mxfp4 = expert < N_core;
            const std::size_t bytes = mxfp4 ? sm86_moe::mxfp4_storage_bytes(H, I)
                                           : sm86_moe::iq2xxs_storage_bytes(H, I);
            storage[static_cast<std::size_t>(expert)].resize(bytes);
            const std::vector<float> values = make_values(H * I, 0.19F * static_cast<float>(expert + 1));
            const Status encoded = mxfp4
                                       ? sm86_moe::encode_mxfp4(values, H, I, storage[static_cast<std::size_t>(expert)])
                                       : sm86_moe::encode_iq2xxs(values, H, I, storage[static_cast<std::size_t>(expert)]);
            require(encoded == Status::ok, "fixture encoding failed");
            experts[static_cast<std::size_t>(expert)] = ExpertWeights{
                storage[static_cast<std::size_t>(expert)].data(), bytes,
                mxfp4 ? sm86_moe::mxfp4_row_bytes(H) : sm86_moe::iq2xxs_row_bytes(H)};
        }
    }

    MoeProblem problem() {
        return MoeProblem{M, H, I, N_core, activations.data(), experts.data(),
                          static_cast<int>(experts.size()), slots.data(), output.data()};
    }
};

float cosine(std::span<const float> lhs, std::span<const float> rhs) {
    require(lhs.size() == rhs.size(), "cosine size mismatch");
    double dot = 0.0;
    double lhs_norm = 0.0;
    double rhs_norm = 0.0;
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        dot += static_cast<double>(lhs[index]) * rhs[index];
        lhs_norm += static_cast<double>(lhs[index]) * lhs[index];
        rhs_norm += static_cast<double>(rhs[index]) * rhs[index];
    }
    return static_cast<float>(dot / std::sqrt(lhs_norm * rhs_norm));
}

void test_constants_and_layout() {
    static_assert(sm86_moe::mxfp4_row_bytes(5120) == 2720);
    static_assert(sm86_moe::iq2xxs_row_bytes(5120) == 1320);
    require(sm86_moe::mxfp4_row_bytes(33) == 34U, "MXFP4 partial block layout");
    require(sm86_moe::iq2xxs_row_bytes(257) == 132U, "IQ2_XXS partial block layout");
    require(sm86_moe::mxfp4_storage_bytes(5120, 2304) == 2720U * 2304U, "MXFP4 storage size");
    require(sm86_moe::iq2xxs_storage_bytes(5120, 2304) == 1320U * 2304U, "IQ2 storage size");
    require(sm86_moe::mxfp4_value(0) == 0.0F && sm86_moe::mxfp4_value(0x8) == -0.0F,
            "MXFP4 codebook");
}

void test_mxfp4_roundtrip() {
    constexpr int H = 65;
    constexpr int I = 3;
    const std::vector<float> values = make_values(H * I, 0.4F);
    std::vector<std::uint8_t> encoded(sm86_moe::mxfp4_storage_bytes(H, I));
    require(sm86_moe::encode_mxfp4(values, H, I, encoded) == Status::ok, "MXFP4 encode");
    require(encoded.size() == 3U * 51U, "MXFP4 bytes");
    const float first = sm86_moe::decode_mxfp4_weight(encoded.data(), 0);
    require(std::isfinite(first), "MXFP4 finite decode");
    std::uint8_t minimum_scale_block[17] = {};
    minimum_scale_block[1] = 1U;
    require(sm86_moe::decode_mxfp4_weight(minimum_scale_block, 0) > 0.0F,
            "MXFP4 E8M0 minimum scale");
    for (int row = 0; row < I; ++row) {
        const auto* row_data = encoded.data() + static_cast<std::size_t>(row) * sm86_moe::mxfp4_row_bytes(H);
        for (int hidden = 0; hidden < H; ++hidden) {
            const float decoded = sm86_moe::decode_mxfp4_weight(
                row_data + static_cast<std::size_t>(hidden / 32) * 17U, hidden % 32);
            require(std::isfinite(decoded), "MXFP4 decoded value");
        }
    }
}

void test_iq2xxs_roundtrip() {
    constexpr int H = 257;
    constexpr int I = 2;
    const std::vector<float> values = make_values(H * I, 0.8F);
    std::vector<std::uint8_t> encoded(sm86_moe::iq2xxs_storage_bytes(H, I));
    require(sm86_moe::encode_iq2xxs(values, H, I, encoded) == Status::ok, "IQ2 encode");
    require(encoded.size() == 2U * 132U, "IQ2 bytes");
    const auto* row_data = encoded.data() + sm86_moe::iq2xxs_row_bytes(H);
    for (int hidden = 0; hidden < H; ++hidden) {
        const float decoded = sm86_moe::decode_iq2xxs_weight(
            row_data + static_cast<std::size_t>(hidden / 256) * 66U, hidden % 256);
        require(std::isfinite(decoded), "IQ2 decoded value");
    }
    std::vector<std::uint8_t> canonical(66U, 0U);
    canonical[1] = 0x3cU;  // FP16 one, all-zero grid/sign words
    require(std::fabs(sm86_moe::decode_iq2xxs_weight(canonical.data(), 0) - 1.0F) < 1.0e-6F,
            "IQ2 canonical scale/grid decode");
}

void test_mixed_batch_reference() {
    Fixture fixture(4, 73, 19, 2, 4);
    fixture.slots = {0, 2, 1, 3};
    const MoeProblem problem = fixture.problem();
    require(sm86_moe::moe_gemv_cpu(problem) == Status::ok, "mixed CPU GEMV");
    std::vector<float> reference(fixture.output.size(), 0.0F);
    for (int row = 0; row < fixture.M; ++row) {
        const int slot = fixture.slots[static_cast<std::size_t>(row)];
        const auto& expert = fixture.experts[static_cast<std::size_t>(slot)];
        for (int column = 0; column < fixture.I; ++column) {
            float sum = 0.0F;
            const auto* weights = expert.data + expert.row_stride * static_cast<std::size_t>(column);
            for (int hidden = 0; hidden < fixture.H; ++hidden) {
                const float decoded = slot < fixture.N_core
                                          ? sm86_moe::decode_mxfp4_weight(
                                                weights + static_cast<std::size_t>(hidden / 32) * 17U,
                                                hidden % 32)
                                          : sm86_moe::decode_iq2xxs_weight(
                                                weights + static_cast<std::size_t>(hidden / 256) * 66U,
                                                hidden % 256);
                sum += fixture.activations[static_cast<std::size_t>(row * fixture.H + hidden)] * decoded;
            }
            reference[static_cast<std::size_t>(row * fixture.I + column)] = sum;
        }
    }
    require(cosine(fixture.output, reference) >= 0.9995F, "mixed cosine parity");
    for (std::size_t index = 0; index < reference.size(); ++index) {
        require(std::fabs(fixture.output[index] - reference[index]) < 1.0e-5F, "mixed exact reference");
    }
}

void test_edge_batches() {
    for (int batch : {1, 8}) {
        Fixture fixture(batch, 1, 3, 1, 2);
        fixture.slots.assign(static_cast<std::size_t>(batch), 0);
        require(sm86_moe::moe_gemv_cpu(fixture.problem()) == Status::ok, "edge batch GEMV");
        for (float value : fixture.output) {
            require(std::isfinite(value), "edge output finite");
        }
    }
}

void test_invalid_inputs() {
    Fixture fixture(2, 17, 5, 1, 2);
    MoeProblem problem = fixture.problem();
    problem.M = 0;
    require(sm86_moe::validate(problem) == Status::invalid_batch, "invalid batch status");
    problem = fixture.problem();
    problem.H = 0;
    require(sm86_moe::validate(problem) == Status::invalid_dimensions, "invalid dimensions status");
    problem = fixture.problem();
    problem.N_core = 3;
    require(sm86_moe::validate(problem) == Status::invalid_core_count, "invalid core status");
    problem = fixture.problem();
    fixture.slots[0] = 99;
    problem.slots = fixture.slots.data();
    require(sm86_moe::validate(problem) == Status::invalid_expert, "invalid slot status");
    problem = fixture.problem();
    problem.activations = nullptr;
    require(sm86_moe::validate(problem) == Status::null_pointer, "null pointer status");
    const std::vector<float> one_value(1U, 1.0F);
    std::vector<std::uint8_t> too_small(1U);
    require(sm86_moe::encode_mxfp4(one_value, 1, 1, too_small) == Status::insufficient_weight_bytes,
            "small MXFP4 destination status");
    require(sm86_moe::encode_iq2xxs(one_value, 1, 1, too_small) == Status::insufficient_weight_bytes,
            "small IQ2 destination status");
}

void test_zero_alloc_hot_path() {
    Fixture fixture(8, 64, 23, 4, 8);
    const MoeProblem problem = fixture.problem();
    allocation_count = 0U;
    count_allocations = true;
    for (int iteration = 0; iteration < 3; ++iteration) {
        require(sm86_moe::moe_gemv_cpu(problem) == Status::ok, "hot path call");
    }
    count_allocations = false;
    require(allocation_count == 0U, "hot path allocated memory");
    require(std::all_of(fixture.output.begin(), fixture.output.end(), [](float value) {
        return std::isfinite(value);
    }), "hot path finite output");
}

void test_status_strings() {
    require(std::string(sm86_moe::status_string(Status::ok)) == "ok", "ok status text");
    require(std::string(sm86_moe::status_string(Status::cuda_unavailable)) == "CUDA unavailable",
            "CUDA status text");
    if (!sm86_moe::cuda_compiled()) {
        require(sm86_moe::moe_gemv_cuda(MoeProblem{}) == Status::cuda_unavailable,
                "CPU CUDA fallback status");
    }
}

void test_default_shape_storage() {
    require(sm86_moe::mxfp4_storage_bytes(sm86_moe::kDefaultHiddenSize,
                                          sm86_moe::kDefaultIntermediateSize) == 6266880U,
            "default MXFP4 storage");
    require(sm86_moe::iq2xxs_storage_bytes(sm86_moe::kDefaultHiddenSize,
                                           sm86_moe::kDefaultIntermediateSize) == 3041280U,
            "default IQ2 storage");
}

void test_cpu_benchmark_smoke() {
    Fixture fixture(2, 256, 31, 1, 2);
    require(sm86_moe::moe_gemv_cpu(fixture.problem()) == Status::ok, "benchmark smoke");
}

int run_case(const std::string& name) {
    if (name == "constants_and_layout") test_constants_and_layout();
    else if (name == "mxfp4_roundtrip") test_mxfp4_roundtrip();
    else if (name == "iq2xxs_roundtrip") test_iq2xxs_roundtrip();
    else if (name == "mixed_batch_reference") test_mixed_batch_reference();
    else if (name == "edge_batches") test_edge_batches();
    else if (name == "invalid_inputs") test_invalid_inputs();
    else if (name == "zero_alloc_hot_path") test_zero_alloc_hot_path();
    else if (name == "status_strings") test_status_strings();
    else if (name == "default_shape_storage") test_default_shape_storage();
    else if (name == "cpu_benchmark_smoke") test_cpu_benchmark_smoke();
    else throw std::runtime_error("unknown test");
    return 0;
}

}  // namespace

void* operator new(std::size_t size) { return allocate_for_test(size); }
void* operator new[](std::size_t size) { return allocate_for_test(size); }
void operator delete(void* pointer) noexcept { release_for_test(pointer); }
void operator delete[](void* pointer) noexcept { release_for_test(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { release_for_test(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { release_for_test(pointer); }

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error("expected one test name");
        }
        return run_case(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
