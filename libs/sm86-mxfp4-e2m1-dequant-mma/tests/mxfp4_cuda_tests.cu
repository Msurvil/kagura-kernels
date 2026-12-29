#include "mxfp4/mxfp4.hpp"
#include "mxfp4/mxfp4_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
void cuda_check(const cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

template <typename T>
T* device_alloc(const std::size_t count) {
  T* result = nullptr;
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&result), count * sizeof(T)), "cudaMalloc");
  return result;
}

template <typename T>
void device_copy_to(T* destination, const std::vector<T>& source) {
  cuda_check(cudaMemcpy(destination, source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice),
             "cudaMemcpy H2D");
}

template <typename T>
std::vector<T> device_copy_from(const T* source, const std::size_t count) {
  std::vector<T> result(count);
  cuda_check(cudaMemcpy(result.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost),
             "cudaMemcpy D2H");
  return result;
}

float max_error(const std::vector<float>& actual, const std::vector<float>& expected) {
  float result = 0.0F;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    result = std::max(result, std::fabs(actual[i] - expected[i]));
  }
  return result;
}

void run_parity() {
  constexpr std::size_t H = 5120U;
  constexpr std::size_t I = 2304U;
  std::mt19937 generator(17U);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  std::vector<float> host_weights(H * I);
  for (float& value : host_weights) value = distribution(generator);
  const auto packed_weights = mxfp4::quantize_matrix(host_weights, H, I);
  const auto device_weights = device_alloc<mxfp4::BlockMXFP4>(packed_weights.size());
  device_copy_to(device_weights, packed_weights);
  const auto device_dequant = device_alloc<std::uint16_t>(mxfp4::kBlockValues);
  std::vector<mxfp4::BlockMXFP4> one_block{packed_weights.front()};
  const auto device_one_block = device_alloc<mxfp4::BlockMXFP4>(1U);
  device_copy_to(device_one_block, one_block);
  mxfp4::launch_dequantize_fp16(device_one_block, device_dequant, 1U);
  cuda_check(cudaDeviceSynchronize(), "fp16 dequant synchronize");
  const auto fp16_values = device_copy_from(device_dequant, mxfp4::kBlockValues);
  mxfp4::launch_dequantize_bf16(device_one_block, device_dequant, 1U);
  cuda_check(cudaDeviceSynchronize(), "bf16 dequant synchronize");
  const auto bf16_values = device_copy_from(device_dequant, mxfp4::kBlockValues);
  for (std::size_t k = 0; k < mxfp4::kBlockValues; ++k) {
    const float expected = mxfp4::decode_value(one_block.front(), k);
    if (std::fabs(mxfp4::fp16_to_float(fp16_values[k]) - expected) > 1.0e-3F ||
        std::fabs(mxfp4::bf16_to_float(bf16_values[k]) - expected) > 1.0e-2F) {
      throw std::runtime_error("CUDA dequant parity failure");
    }
  }
  cuda_check(cudaFree(device_one_block), "cudaFree one block");
  cuda_check(cudaFree(device_dequant), "cudaFree dequant output");
  for (const std::size_t M : {1U, 4U, 5U, 8U}) {
    std::vector<float> host_activations(M * I);
    for (std::size_t i = 0; i < host_activations.size(); ++i) {
      host_activations[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) / 8.0F;
    }
    const auto device_activations = device_alloc<float>(host_activations.size());
    const auto device_output = device_alloc<float>(M * H);
    device_copy_to(device_activations, host_activations);
    mxfp4::launch_gemv(device_activations, device_weights, device_output, M, H, I);
    cuda_check(cudaDeviceSynchronize(), "gemv synchronize");
    const auto actual = device_copy_from(device_output, M * H);
    std::vector<float> expected(M * H);
    mxfp4::reference_gemv(host_activations, packed_weights, M, H, I, expected);
    const float error = max_error(actual, expected);
    std::cout << "CUDA GEMV M=" << M << " max_abs_err=" << std::setprecision(8) << error << '\n';
    if (!(error < 1.0e-3F)) throw std::runtime_error("CUDA GEMV parity failure");
    cuda_check(cudaFree(device_activations), "cudaFree activations");
    cuda_check(cudaFree(device_output), "cudaFree output");
  }
  for (const std::size_t M : {64U, 128U}) {
    std::vector<float> host_activations(M * I);
    for (std::size_t i = 0; i < host_activations.size(); ++i) {
      host_activations[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) / 8.0F;
    }
    const auto device_activations = device_alloc<float>(host_activations.size());
    const auto device_output = device_alloc<float>(M * H);
    device_copy_to(device_activations, host_activations);
    mxfp4::launch_prefill(device_activations, device_weights, device_output, M, H, I);
    cuda_check(cudaDeviceSynchronize(), "prefill synchronize");
    const auto actual = device_copy_from(device_output, M * H);
    std::vector<float> expected(M * H);
    mxfp4::reference_gemm(host_activations, packed_weights, M, H, I, expected);
    const float error = max_error(actual, expected);
    std::cout << "CUDA prefill M=" << M << " max_abs_err=" << std::setprecision(8) << error << '\n';
    if (!(error < 1.0e-3F)) throw std::runtime_error("CUDA prefill parity failure");
    cuda_check(cudaFree(device_activations), "cudaFree activations");
    cuda_check(cudaFree(device_output), "cudaFree output");
  }
  cuda_check(cudaFree(device_weights), "cudaFree weights");
}

void run_benchmark() {
  constexpr std::size_t M = 128U;
  constexpr std::size_t H = 5120U;
  constexpr std::size_t I = 2304U;
  std::vector<float> host_activations(M * I, 0.25F);
  std::vector<float> host_weights(H * I, 0.125F);
  const auto packed_weights = mxfp4::quantize_matrix(host_weights, H, I);
  const auto device_weights = device_alloc<mxfp4::BlockMXFP4>(packed_weights.size());
  const auto device_activations = device_alloc<float>(host_activations.size());
  const auto device_output = device_alloc<float>(M * H);
  device_copy_to(device_weights, packed_weights);
  device_copy_to(device_activations, host_activations);
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cuda_check(cudaEventCreate(&start), "cudaEventCreate");
  cuda_check(cudaEventCreate(&stop), "cudaEventCreate");
  cuda_check(cudaEventRecord(start), "cudaEventRecord");
  mxfp4::launch_prefill(device_activations, device_weights, device_output, M, H, I);
  cuda_check(cudaEventRecord(stop), "cudaEventRecord");
  cuda_check(cudaEventSynchronize(stop), "cudaEventSynchronize");
  float milliseconds = 0.0F;
  cuda_check(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
  const double seconds = static_cast<double>(milliseconds) * 1.0e-3;
  const double bytes = static_cast<double>(packed_weights.size() * sizeof(mxfp4::BlockMXFP4) +
                                           host_activations.size() * sizeof(float) +
                                           M * H * sizeof(float));
  const double tflops = 2.0 * static_cast<double>(M) * H * I / seconds / 1.0e12;
  std::cout << std::fixed << std::setprecision(3)
            << "CUDA prefill M=" << M << " time_ms=" << milliseconds
            << " effective_HBM_GBps=" << bytes / seconds / 1.0e9
            << " effective_TFLOP_s=" << tflops << '\n';
  cuda_check(cudaEventDestroy(start), "cudaEventDestroy");
  cuda_check(cudaEventDestroy(stop), "cudaEventDestroy");
  cuda_check(cudaFree(device_weights), "cudaFree weights");
  cuda_check(cudaFree(device_activations), "cudaFree activations");
  cuda_check(cudaFree(device_output), "cudaFree output");
}
} // namespace

int main(int argc, char** argv) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    std::cout << "CUDA device unavailable, test skipped\n";
    return 0;
  }
  if (argc != 2) return 2;
  try {
    if (std::string_view(argv[1]) == "parity") run_parity();
    else if (std::string_view(argv[1]) == "benchmark") run_benchmark();
    else return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

