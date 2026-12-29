// Copyright (c) 2026 Open Source Contributors
// SPDX-License-Identifier: MIT
#include "sm86_mxfp4_iq2xxs_dual_moe_cta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) return 0;
    const int iterations = argc > 1 ? std::max(1, std::atoi(argv[1])) : 20;
    constexpr int M = 8;
    constexpr int H = sm86_moe::kDefaultHiddenSize;
    constexpr int I = sm86_moe::kDefaultIntermediateSize;
    constexpr int core = 4;
    constexpr int expert_count = 8;
    std::vector<float> host_activations(static_cast<std::size_t>(M * H), 1.0F);
    std::vector<int> host_slots(static_cast<std::size_t>(M));
    for (int row = 0; row < M; ++row) host_slots[static_cast<std::size_t>(row)] = row;
    std::vector<std::vector<std::uint8_t>> host_storage(expert_count);
    std::vector<sm86_moe::ExpertWeights> host_descriptors(expert_count);
    for (int expert = 0; expert < expert_count; ++expert) {
        const bool mxfp4 = expert < core;
        host_storage[expert].resize(mxfp4 ? sm86_moe::mxfp4_storage_bytes(H, I)
                                         : sm86_moe::iq2xxs_storage_bytes(H, I), 0U);
        if (mxfp4) {
            for (std::size_t offset = 0; offset < host_storage[expert].size(); offset += 17U) {
                host_storage[expert][offset] = 127U;
                for (std::size_t i = 1; i < 17U; ++i) host_storage[expert][offset + i] = 0x22U;
            }
        } else {
            for (std::size_t offset = 0; offset < host_storage[expert].size(); offset += 66U) {
                host_storage[expert][offset] = 0;
                host_storage[expert][offset + 1] = 0x3cU;
                for (std::size_t i = 2; i < 66U; ++i) host_storage[expert][offset + i] = 0xaaU;
            }
        }
        host_descriptors[expert] = {nullptr, host_storage[expert].size(),
                                    mxfp4 ? sm86_moe::mxfp4_row_bytes(H) : sm86_moe::iq2xxs_row_bytes(H)};
    }
    float* device_activations = nullptr;
    float* device_output = nullptr;
    int* device_slots = nullptr;
    sm86_moe::ExpertWeights* device_descriptors = nullptr;
    if (cudaMalloc(&device_activations, sizeof(float) * host_activations.size()) != cudaSuccess ||
        cudaMalloc(&device_output, sizeof(float) * static_cast<std::size_t>(M * I)) != cudaSuccess ||
        cudaMalloc(&device_slots, sizeof(int) * host_slots.size()) != cudaSuccess ||
        cudaMalloc(&device_descriptors, sizeof(sm86_moe::ExpertWeights) * expert_count) != cudaSuccess) {
        return 1;
    }
    std::vector<std::uint8_t*> device_weights(expert_count, nullptr);
    std::vector<sm86_moe::ExpertWeights> device_host_descriptors = host_descriptors;
    for (int expert = 0; expert < expert_count; ++expert) {
        if (cudaMalloc(&device_weights[expert], host_storage[expert].size()) != cudaSuccess) return 1;
        if (cudaMemcpy(device_weights[expert], host_storage[expert].data(), host_storage[expert].size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) return 1;
        device_host_descriptors[expert].data = device_weights[expert];
    }
    cudaMemcpy(device_activations, host_activations.data(), sizeof(float) * host_activations.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_slots, host_slots.data(), sizeof(int) * host_slots.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_descriptors, device_host_descriptors.data(), sizeof(sm86_moe::ExpertWeights) * expert_count,
               cudaMemcpyHostToDevice);
    const sm86_moe::MoeProblem problem{M, H, I, core, device_activations, device_descriptors,
                                       expert_count, device_slots, device_output};
    if (sm86_moe::moe_gemv_cuda(problem) != sm86_moe::Status::ok || cudaDeviceSynchronize() != cudaSuccess) return 1;
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    cudaEventCreate(&begin);
    cudaEventCreate(&end);
    cudaEventRecord(begin);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        if (sm86_moe::moe_gemv_cuda(problem) != sm86_moe::Status::ok) return 1;
    }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float milliseconds = 0.0F;
    cudaEventElapsedTime(&milliseconds, begin, end);
    const double bytes = static_cast<double>(M / 2) * I * sm86_moe::mxfp4_row_bytes(H) +
                         static_cast<double>(M / 2) * I * sm86_moe::iq2xxs_row_bytes(H);
    std::cout << std::fixed << std::setprecision(3)
              << "sm86 CUDA M=" << M << " H=" << H << " I=" << I
              << " effective_weight_GBps=" << bytes * iterations / (milliseconds * 1.0e6) << '\n';
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    for (auto* pointer : device_weights) cudaFree(pointer);
    cudaFree(device_descriptors);
    cudaFree(device_slots);
    cudaFree(device_output);
    cudaFree(device_activations);
    return 0;
}
