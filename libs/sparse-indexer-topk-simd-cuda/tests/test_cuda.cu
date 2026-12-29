// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include "sparse_indexer/cuda_indexer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using sparse_indexer::kTopK;

void check_cuda(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(error));
  }
}

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

bool no_cuda_device() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
    std::cout << "CUDA tests skipped because no usable device is present\n";
    return true;
  }
  check_cuda(status, "cudaGetDeviceCount");
  if (device_count == 0) {
    std::cout << "CUDA tests skipped because no device is present\n";
    return true;
  }
  return false;
}

std::vector<std::int32_t> cpu_reference(const std::vector<float>& scores) {
  sparse_indexer::Workspace workspace(scores.size());
  std::vector<std::int32_t> output(kTopK);
  require(sparse_indexer::exact_top_k(scores.data(), scores.size(), output.data(),
                                      workspace) == sparse_indexer::Status::Success,
          "CPU reference failed");
  return output;
}

void check_exact() {
  constexpr std::size_t length = 4096;
  std::vector<float> scores(length);
  for (std::size_t index = 0; index < length; ++index) {
    scores[index] = static_cast<float>((index * 31) % 23);
  }
  float* device_scores = nullptr;
  std::int32_t* device_output = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_scores),
                        length * sizeof(float)),
             "cudaMalloc scores");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_output),
                        kTopK * sizeof(std::int32_t)),
             "cudaMalloc output");
  check_cuda(cudaMemcpy(device_scores, scores.data(), length * sizeof(float),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy scores");
  sparse_indexer::CudaWorkspace workspace(length);
  check_cuda(workspace.exact(device_scores, length, device_output),
             "CudaWorkspace::exact");
  check_cuda(cudaDeviceSynchronize(), "exact synchronize");
  std::vector<std::int32_t> output(kTopK);
  check_cuda(cudaMemcpy(output.data(), device_output, kTopK * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy output");
  const auto expected = cpu_reference(scores);
  require(output == expected, "CUDA exact output differs from CPU reference");
  cudaFree(device_scores);
  cudaFree(device_output);
}

void check_graph() {
  constexpr std::size_t length = 32768;
  std::vector<float> scores(length);
  for (std::size_t index = 0; index < length; ++index) {
    scores[index] = 10.0F - static_cast<float>(index) * 0.0001F +
                    static_cast<float>((index * 7) % 11) * 0.00001F;
  }
  float* device_scores = nullptr;
  std::int32_t* device_output = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaStream_t stream = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_scores),
                        length * sizeof(float)),
             "cudaMalloc graph scores");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_output),
                        kTopK * sizeof(std::int32_t)),
             "cudaMalloc graph output");
  check_cuda(cudaMemcpy(device_scores, scores.data(), length * sizeof(float),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy graph scores");
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
  sparse_indexer::CudaWorkspace workspace(length);
  sparse_indexer::TwoStageOptions options;
  options.candidate_blocks = 64;
  check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
             "cudaStreamBeginCapture");
  check_cuda(workspace.two_stage(device_scores, length, device_output, options,
                                 stream),
             "graph two-stage enqueue");
  check_cuda(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
  check_cuda(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
             "cudaGraphInstantiate");
  check_cuda(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
  check_cuda(cudaStreamSynchronize(stream), "graph synchronize");
  std::vector<std::int32_t> output(kTopK);
  check_cuda(cudaMemcpy(output.data(), device_output, kTopK * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy graph output");
  sparse_indexer::Workspace cpu_workspace(length);
  std::vector<std::int32_t> expected(kTopK);
  require(sparse_indexer::two_stage_top_k(
              scores.data(), length, expected.data(), cpu_workspace, options) ==
              sparse_indexer::Status::Success,
          "CPU graph reference failed");
  require(output == expected, "CUDA graph output differs from CPU reference");
  cudaGraphExecDestroy(executable);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  cudaFree(device_scores);
  cudaFree(device_output);
}

void check_latency() {
  cudaDeviceProp properties{};
  check_cuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
  std::cout << "CUDA device=" << properties.name << '\n';
  constexpr std::size_t max_length = 131072;
  std::vector<float> scores(max_length);
  for (std::size_t index = 0; index < max_length; ++index) {
    scores[index] = 8.0F - static_cast<float>(index % 4096) * 0.001F;
  }
  float* device_scores = nullptr;
  std::int32_t* device_output = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_scores),
                        max_length * sizeof(float)),
             "cudaMalloc latency scores");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_output),
                        kTopK * sizeof(std::int32_t)),
             "cudaMalloc latency output");
  check_cuda(cudaMemcpy(device_scores, scores.data(),
                        max_length * sizeof(float), cudaMemcpyHostToDevice),
             "cudaMemcpy latency scores");
  sparse_indexer::CudaWorkspace workspace(max_length);
  sparse_indexer::TwoStageOptions options;
  options.candidate_blocks = 64;
  cudaEvent_t begin = nullptr;
  cudaEvent_t end = nullptr;
  check_cuda(cudaEventCreate(&begin), "cudaEventCreate begin");
  check_cuda(cudaEventCreate(&end), "cudaEventCreate end");
  for (const std::size_t length : {std::size_t{32768}, std::size_t{65536},
                                   std::size_t{131072}}) {
    check_cuda(cudaEventRecord(begin), "cudaEventRecord begin");
    for (int iteration = 0; iteration < 10; ++iteration) {
      check_cuda(workspace.two_stage(device_scores, length, device_output, options),
                 "CUDA latency enqueue");
    }
    check_cuda(cudaEventRecord(end), "cudaEventRecord end");
    check_cuda(cudaEventSynchronize(end), "cudaEventSynchronize end");
    float milliseconds = 0.0F;
    check_cuda(cudaEventElapsedTime(&milliseconds, begin, end),
               "cudaEventElapsedTime");
    std::cout << "CUDA sm_86 two-stage L=" << length << " latency_us="
              << (milliseconds * 100.0F) << '\n';
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  cudaFree(device_scores);
  cudaFree(device_output);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (no_cuda_device()) return 0;
    const std::string test = argc > 1 ? argv[1] : "all";
    if (test == "exact" || test == "all") check_exact();
    if (test == "graph" || test == "all") check_graph();
    if (test == "latency" || test == "all") check_latency();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA FAIL: " << error.what() << '\n';
    return 1;
  }
}
