#include <rmsnorm_q8/rmsnorm_q8.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
namespace rq = rmsnorm_q8;
constexpr std::size_t width = 5120;
constexpr std::size_t sweep_rows = 5120;
constexpr std::size_t trials = 7;

enum Method : std::size_t { fused, unfused, scalar, methods };

template<class Input>
void benchmark(bool hot) {
    constexpr bool fp32 = std::is_same_v<Input, float>;
    constexpr auto stride = width / rq::block_size;
    const auto rows = hot ? 256 : sweep_rows;
    std::vector<Input> x(rows * width);
    std::vector<float> gamma(width);
    std::vector<rq::Block> out(rows * stride);
    std::vector<float> scratch(rows * width);

    std::mt19937 rng(314159);
    const auto sample = [&] {
        return static_cast<float>(static_cast<int>(rng() % 65536u) - 32768) / 16384.0f;
    };
    for (auto& v : gamma) {
        v = 1 + 0.25f * sample();
    }
    for (auto& v : x) {
        if constexpr (fp32) {
            v = sample();
        } else {
            v = rq::BFloat16::from_float(sample());
        }
    }

    std::uint64_t checksum = 0;
    for (const std::size_t batch : {1, 16, 64, 256}) {
        const rq::Shape shape{batch, width};
        const auto sweep = [&](Method method) {
            const auto start = std::chrono::steady_clock::now();
            for (std::size_t row = 0; row < sweep_rows; row += batch) {
                const auto offset = hot ? 0 : row;
                const auto input = std::span<const Input>(x).subspan(offset * width, batch * width);
                auto output = std::span(out).subspan(offset * stride, batch * stride);
                rq::Status status;
                if (method == fused) {
                    status = rq::fused_avx2(shape, input, gamma, output);
                } else if (method == unfused) {
                    auto tmp = std::span(scratch).subspan(offset * width, batch * width);
                    status = rq::unfused_avx2(shape, input, gamma, output, tmp);
                } else {
                    status = rq::reference(shape, input, gamma, output);
                }
                if (status != rq::Status::ok) {
                    std::abort();
                }
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            const auto used = hot ? batch * stride : out.size();
            for (std::size_t i = 0; i < used; i += 257) {
                checksum = checksum * 31 + static_cast<std::uint32_t>(out[i].sum);
            }
            return std::chrono::duration<double, std::micro>(elapsed).count() / sweep_rows;
        };

        std::array<std::array<double, trials>, methods> times{};
        for (std::size_t trial = 0; trial <= trials; ++trial) {
            for (std::size_t k = 0; k < methods; ++k) {
                const auto method = static_cast<Method>((trial + k) % methods);
                const auto us = sweep(method);
                if (trial != 0) {
                    times[method][trial - 1] = us;
                }
            }
        }
        std::array<double, methods> us{};
        std::array<double, methods> gbps{};
        for (std::size_t k = 0; k < methods; ++k) {
            std::sort(times[k].begin(), times[k].end());
            us[k] = times[k][trials / 2];
            const auto bytes = width * (2 * sizeof(Input) + sizeof(float)) +
                               stride * sizeof(rq::Block) +
                               (k == unfused ? 2 * width * sizeof(float) : 0);
            gbps[k] = static_cast<double>(bytes) / (us[k] * 1000.0);
        }
        std::printf("%4s %3zu  %7.3f %6.2f   %7.3f %6.2f   %7.3f %6.2f    %5.2fx %5.2fx\n",
                    fp32 ? "FP32" : "BF16", batch, us[fused], gbps[fused], us[unfused],
                    gbps[unfused], us[scalar], gbps[scalar], us[unfused] / us[fused],
                    us[scalar] / us[fused]);
        std::fflush(stdout);
    }
    std::printf("checksum %016llx\n", static_cast<unsigned long long>(checksum));
}
} // namespace

int main(int argc, char** argv) {
    const bool hot = argc == 2 && std::string_view(argv[1]) == "--hot";
    if (argc != 1 && !hot) {
        std::fprintf(stderr, "Usage: rmsnorm_q8_bench [--hot]\n");
        return EXIT_FAILURE;
    }
    if (!rq::avx2_available()) {
        std::fprintf(stderr, "AVX2 and FMA are required for this benchmark.\n");
        return EXIT_FAILURE;
    }
    std::printf("D=%zu, %s, %zu rows/sweep, median of %zu sweeps\n", width,
                hot ? "repeated batch" : "streaming", sweep_rows, trials);
    std::puts("           Fused AVX2     Unfused AVX2       Scalar       Fused speedup");
    std::puts("Type   T   us/row   GB/s    us/row   GB/s    us/row   GB/s   vs U   vs S");
    benchmark<float>(hot);
    benchmark<rq::BFloat16>(hot);
}
