// Copyright (c) 2026 Open Source Contributors
// SPDX-License-Identifier: MIT
#include "sm86_mxfp4_iq2xxs_dual_moe_cta.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

namespace {

bool check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(error) << '\n';
        return false;
    }
    return true;
}

float cosine(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    double dot = 0.0;
    double left_norm = 0.0;
    double right_norm = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        dot += static_cast<double>(lhs[i]) * rhs[i];
        left_norm += static_cast<double>(lhs[i]) * lhs[i];
        right_norm += static_cast<double>(rhs[i]) * rhs[i];
    }
    return static_cast<float>(dot / std::sqrt(left_norm * right_norm));
}

}  // namespace

int main() {
    int device_count = 0;
    if (!check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) return 1;
    if (device_count == 0) return 0;

    constexpr int M = 4;
    constexpr int H = 64;
    constexpr int I = 7;
    constexpr int core = 1;
    constexpr int experts_count = 2;
    std::vector<float> host_activations(static_cast<std::size_t>(M * H));
    for (int i = 0; i < M * H; ++i) {
        host_activations[static_cast<std::size_t>(i)] = std::sin(0.09F * static_cast<float>(i + 1));
    }
    std::vector<int> host_slots = {0, 1, 0, 1};
    std::vector<std::vector<std::uint8_t>> host_storage(experts_count);
    std::vector<sm86_moe::ExpertWeights> host_descriptors(experts_count);
    for (int expert = 0; expert < experts_count; ++expert) {
        const bool mxfp4 = expert < core;
        host_storage[expert].resize(mxfp4 ? sm86_moe::mxfp4_storage_bytes(H, I)
                                         : sm86_moe::iq2xxs_storage_bytes(H, I));
        std::vector<float> matrix(static_cast<std::size_t>(H * I));
        for (int i = 0; i < H * I; ++i) {
            matrix[static_cast<std::size_t>(i)] = std::cos(0.03F * static_cast<float>(i + expert + 1));
        }
        const auto status = mxfp4
                                ? sm86_moe::encode_mxfp4(matrix, H, I, host_storage[expert])
                                : sm86_moe::encode_iq2xxs(matrix, H, I, host_storage[expert]);
        if (status != sm86_moe::Status::ok) return 1;
        host_descriptors[expert] = {
            host_storage[expert].data(), host_storage[expert].size(),
            mxfp4 ? sm86_moe::mxfp4_row_bytes(H) : sm86_moe::iq2xxs_row_bytes(H)};
    }
    std::vector<float> host_reference(static_cast<std::size_t>(M * I));
    const sm86_moe::MoeProblem host_problem{M, H, I, core, host_activations.data(),
                                            host_descriptors.data(), experts_count,
                                            host_slots.data(), host_reference.data()};
    if (sm86_moe::moe_gemv_cpu(host_problem) != sm86_moe::Status::ok) return 1;

    float* device_activations = nullptr;
    float* device_output = nullptr;
    int* device_slots = nullptr;
    sm86_moe::ExpertWeights* device_descriptors = nullptr;
    std::vector<sm86_moe::ExpertWeights> device_host_descriptors = host_descriptors;
    if (!check(cudaMalloc(&device_activations, sizeof(float) * host_activations.size()), "cudaMalloc activations") ||
        !check(cudaMalloc(&device_output, sizeof(float) * static_cast<std::size_t>(M * I)), "cudaMalloc output") ||
        !check(cudaMalloc(&device_slots, sizeof(int) * host_slots.size()), "cudaMalloc slots") ||
        !check(cudaMalloc(&device_descriptors, sizeof(sm86_moe::ExpertWeights) * experts_count),
               "cudaMalloc descriptors")) {
        return 1;
    }
    std::vector<std::uint8_t*> device_weights(experts_count, nullptr);
    for (int expert = 0; expert < experts_count; ++expert) {
        if (!check(cudaMalloc(&device_weights[expert], host_storage[expert].size()), "cudaMalloc weights") ||
            !check(cudaMemcpy(device_weights[expert], host_storage[expert].data(), host_storage[expert].size(),
                              cudaMemcpyHostToDevice),
                   "copy weights")) {
            return 1;
        }
        device_host_descriptors[expert].data = device_weights[expert];
    }
    if (!check(cudaMemcpy(device_activations, host_activations.data(), sizeof(float) * host_activations.size(),
                          cudaMemcpyHostToDevice),
               "copy activations") ||
        !check(cudaMemcpy(device_slots, host_slots.data(), sizeof(int) * host_slots.size(), cudaMemcpyHostToDevice),
               "copy slots") ||
        !check(cudaMemcpy(device_descriptors, device_host_descriptors.data(),
                          sizeof(sm86_moe::ExpertWeights) * experts_count, cudaMemcpyHostToDevice),
               "copy descriptors")) {
        return 1;
    }
    sm86_moe::MoeProblem device_problem{M, H, I, core, device_activations, device_descriptors,
                                        experts_count, device_slots, device_output};
    if (sm86_moe::moe_gemv_cuda(device_problem) != sm86_moe::Status::ok ||
        !check(cudaDeviceSynchronize(), "synchronize") ) {
        return 1;
    }
    std::vector<float> device_result(host_reference.size());
    if (!check(cudaMemcpy(device_result.data(), device_output, sizeof(float) * device_result.size(),
                          cudaMemcpyDeviceToHost),
               "copy output") ||
        cosine(host_reference, device_result) < 0.9995F) {
        return 1;
    }

    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (!check(cudaStreamCreate(&stream), "stream create") ||
        !check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin graph capture") ||
        sm86_moe::moe_gemv_cuda(device_problem, stream) != sm86_moe::Status::ok ||
        !check(cudaStreamEndCapture(stream, &graph), "end graph capture") ||
        !check(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate graph") ||
        !check(cudaGraphLaunch(graph_exec, stream), "launch graph") ||
        !check(cudaStreamSynchronize(stream), "graph synchronize")) {
        return 1;
    }
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    for (auto* pointer : device_weights) cudaFree(pointer);
    cudaFree(device_descriptors);
    cudaFree(device_slots);
    cudaFree(device_output);
    cudaFree(device_activations);
    return 0;
}
