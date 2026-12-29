#include "kquant/kquant.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

struct Result {
  double seconds = 0.0;
  kquant::SqnrReport report{};
};

Result run(kquant::Format format, std::span<const float> input, std::span<float> scratch,
           std::span<std::byte> storage, kquant::Path path) {
  kquant::EncodeOptions options{};
  options.path = path;
  const auto start = std::chrono::steady_clock::now();
  constexpr int repetitions = 3;
  for (int repeat = 0; repeat < repetitions; ++repeat) kquant::encode(format, input, storage, options);
  const auto stop = std::chrono::steady_clock::now();
  return {std::chrono::duration<double>(stop - start).count() / repetitions,
          kquant::audit(format, input, storage, scratch, path)};
}

}  // namespace

int main() {
  constexpr std::size_t rows = 5120;
  constexpr std::size_t columns = 2304;
  constexpr std::size_t count = rows * columns;
  std::vector<float> input(count);
  std::mt19937 generator(20261229u);
  std::normal_distribution<float> distribution(0.0f, 1.0f);
  for (std::size_t i = 0; i < count; ++i) input[i] = distribution(generator) + 0.1f * std::sin(static_cast<float>(i % columns) * 0.01f);
  std::vector<float> scratch(count);
  std::cout << "matrix=" << rows << "x" << columns << " weights=" << count << '\n';
  std::cout << std::fixed << std::setprecision(3);
  for (const auto format : {kquant::Format::q8_0, kquant::Format::sb4, kquant::Format::sb6}) {
    std::vector<std::byte> storage(kquant::encoded_size(format, count));
    const Result scalar = run(format, input, scratch, storage, kquant::Path::scalar);
    const Result avx2 = run(format, input, scratch, storage, kquant::Path::avx2);
    const double scalar_gbps = static_cast<double>(storage.size()) / scalar.seconds / 1.0e9;
    const double avx2_gbps = static_cast<double>(storage.size()) / avx2.seconds / 1.0e9;
    const double scalar_mweights = static_cast<double>(count) / scalar.seconds / 1.0e6;
    const double avx2_mweights = static_cast<double>(count) / avx2.seconds / 1.0e6;
    std::cout << (format == kquant::Format::q8_0 ? "Q8_0" : format == kquant::Format::sb4 ? "SB4" : "SB6")
              << " scalar_GBps=" << scalar_gbps << " avx2_GBps=" << avx2_gbps
              << " scalar_Mweights=" << scalar_mweights << " avx2_Mweights=" << avx2_mweights
              << " SQNR_dB=" << avx2.report.sqnr_db << " RMSE=" << avx2.report.rmse
              << " max_abs_err=" << avx2.report.max_abs_err << " cosine=" << avx2.report.cosine << '\n';
  }
}
