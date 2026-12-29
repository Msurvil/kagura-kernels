#include "mxfp4/mxfp4.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
  constexpr std::size_t M = 1U;
  constexpr std::size_t H = 5120U;
  constexpr std::size_t I = 2304U;
  std::vector<float> activations(M * I, 0.25F);
  std::vector<float> dense_weights(H * I, 0.125F);
  const auto weights = mxfp4::quantize_matrix(dense_weights, H, I);
  std::vector<float> output(M * H, 0.0F);
  const auto start = std::chrono::steady_clock::now();
  mxfp4::reference_gemv(activations, weights, M, H, I, output);
  const auto stop = std::chrono::steady_clock::now();
  const double seconds = std::chrono::duration<double>(stop - start).count();
  const double bytes = static_cast<double>(weights.size() * sizeof(mxfp4::BlockMXFP4) +
                                           activations.size() * sizeof(float) +
                                           output.size() * sizeof(float));
  const double tflops = (2.0 * static_cast<double>(M) * H * I) / seconds / 1.0e12;
  std::cout << std::fixed << std::setprecision(3)
            << "CPU MXFP4 GEMV H=" << H << " I=" << I << " M=" << M << '\n'
            << "  time_ms=" << seconds * 1.0e3 << " effective_GBps=" << bytes / seconds / 1.0e9
            << " effective_TFLOP_s=" << tflops << " checksum=" << output[0] << '\n';
  return 0;
}

