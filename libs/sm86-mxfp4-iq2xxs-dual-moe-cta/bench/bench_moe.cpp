// Copyright (c) 2026 Open Source Contributors
// SPDX-License-Identifier: MIT
#include "sm86_mxfp4_iq2xxs_dual_moe_cta.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

std::vector<float> make_matrix(int count, float phase) {
    std::vector<float> result(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        const float x = static_cast<float>(index + 1);
        result[static_cast<std::size_t>(index)] = 0.55F * std::sin(0.00071F * x + phase) +
                                                  0.45F * std::cos(0.00013F * x - phase);
    }
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    const int iterations = argc > 1 ? std::max(1, std::atoi(argv[1])) : 2;
    const int batch = argc > 2 ? std::clamp(std::atoi(argv[2]), 1, sm86_moe::kMaxBatch) : 2;
    constexpr int H = sm86_moe::kDefaultHiddenSize;
    constexpr int I = sm86_moe::kDefaultIntermediateSize;
    constexpr int core = 1;
    constexpr int expert_count = 2;

    std::vector<float> activations = make_matrix(batch * H, 0.2F);
    std::vector<int> slots(static_cast<std::size_t>(batch));
    for (int row = 0; row < batch; ++row) slots[static_cast<std::size_t>(row)] = row & 1;
    std::vector<std::vector<std::uint8_t>> storage(expert_count);
    std::vector<sm86_moe::ExpertWeights> experts(expert_count);
    for (int expert = 0; expert < expert_count; ++expert) {
        const bool mxfp4 = expert < core;
        storage[expert].resize(mxfp4 ? sm86_moe::mxfp4_storage_bytes(H, I)
                                    : sm86_moe::iq2xxs_storage_bytes(H, I));
        const std::vector<float> matrix = make_matrix(H * I, 0.3F + static_cast<float>(expert));
        const auto status = mxfp4
                                ? sm86_moe::encode_mxfp4(matrix, H, I, storage[expert])
                                : sm86_moe::encode_iq2xxs(matrix, H, I, storage[expert]);
        if (status != sm86_moe::Status::ok) {
            std::cerr << "encoding failed: " << sm86_moe::status_string(status) << '\n';
            return 1;
        }
        experts[expert] = {storage[expert].data(), storage[expert].size(),
                           mxfp4 ? sm86_moe::mxfp4_row_bytes(H) : sm86_moe::iq2xxs_row_bytes(H)};
    }
    std::vector<float> output(static_cast<std::size_t>(batch * I));
    const sm86_moe::MoeProblem problem{batch, H, I, core, activations.data(), experts.data(),
                                       expert_count, slots.data(), output.data()};
    if (sm86_moe::moe_gemv_cpu(problem) != sm86_moe::Status::ok) {
        std::cerr << "warmup failed\n";
        return 1;
    }
    const auto start = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration) {
        if (sm86_moe::moe_gemv_cpu(problem) != sm86_moe::Status::ok) return 1;
    }
    const auto stop = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    const double mxfp_bytes = static_cast<double>((batch + 1) / 2) * I * sm86_moe::mxfp4_row_bytes(H);
    const double iq_bytes = static_cast<double>(batch / 2) * I * sm86_moe::iq2xxs_row_bytes(H);
    const double effective_gbps = (mxfp_bytes + iq_bytes) * iterations / seconds / 1.0e9;
    std::cout << "sm86-moe CPU benchmark\n"
              << "shape M=" << batch << " H=" << H << " I=" << I << " iterations=" << iterations << '\n'
              << std::fixed << std::setprecision(3)
              << "elapsed_s=" << seconds << " effective_weight_GBps=" << effective_gbps << '\n'
              << "checksum=" << output[0] << '\n';
    return 0;
}
