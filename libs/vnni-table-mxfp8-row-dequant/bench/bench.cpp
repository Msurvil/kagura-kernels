#include "vnni_table_mxfp8_row_dequant.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

template <typename Kernel>
double run_kernel(Kernel&& kernel, std::size_t iterations,
                  std::size_t bytes, float& checksum) {
    const auto begin = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        kernel();
    }
    const auto end = std::chrono::steady_clock::now();
    checksum += static_cast<float>(iterations & 1u);
    const double seconds =
        std::chrono::duration<double>(end - begin).count();
    return (static_cast<double>(bytes) * static_cast<double>(iterations)) /
           (seconds * 1.0e9);
}

}  // namespace

int main() {
    constexpr std::size_t row_dim = 5120;
    constexpr std::size_t batch = 8;
    constexpr std::size_t iterations = 1200;
    const std::size_t bytes = row_dim * batch;
    std::vector<std::uint8_t> packed(bytes);
    std::vector<std::uint8_t> scales((row_dim / 32) * batch, 127u);
    std::vector<float> output(bytes, 0.0f);
    for (std::size_t i = 0; i < packed.size(); ++i) {
        packed[i] = static_cast<std::uint8_t>((i * 37u + 11u) & 0xffu);
    }

    float checksum = 0.0f;
    const double scalar_gbps = run_kernel(
        [&] {
            vnni_table_mxfp8::dequantize_rows_scalar(
                packed.data(), scales.data(), row_dim, batch, output.data());
            checksum += output[(checksum == 0.0f) ? 0u : 1u];
        },
        iterations, bytes, checksum);
    const double avx2_gbps = run_kernel(
        [&] {
            vnni_table_mxfp8::detail::dequantize_rows_avx2(
                packed.data(), scales.data(), row_dim, batch, output.data());
            checksum += output[(checksum == 0.0f) ? 0u : 1u];
        },
        iterations, bytes, checksum);

    std::printf("MXFP8 row dequant benchmark (%zu x %zu, %zu iterations)\n",
                batch, row_dim, iterations);
    std::printf("path\tGB/s\n");
    std::printf("Scalar\t%.3f\n", scalar_gbps);
    std::printf("AVX2+FMA\t%.3f\n", avx2_gbps);
    std::printf("AVX2 runtime support\t%s\n",
                vnni_table_mxfp8::avx2_supported() ? "yes" : "no");
    std::printf("AVX-VNNI runtime support\t%s\n",
                vnni_table_mxfp8::avxvnni_supported() ? "yes" : "no");
    std::printf("checksum\t%.3f\n", checksum);
    return 0;
}
