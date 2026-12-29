#include <qmse/search.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t groups = 65'536;
constexpr std::size_t width = 128;

std::vector<float> dataset() {
    std::vector<float> data(groups * width);
    std::uint64_t state = 0xb2a49783d60cef51ULL;
    for (float& value : data) {
        state = state * 0x345af92bd928572dULL + 0x791f642e357d450bULL;
        const double u = (double((state >> 32) & 0x7fffffffU) + 0.5) * 0x1p-31;
        value = static_cast<float>((state >> 63 ? -1.0 : 1.0) * std::log(u));
    }
    return data;
}

bool measure(std::span<const float> data, const qmse::Options& options) {
    double baseline = 0.0, optimized = 0.0;
    std::size_t evaluations = 0, capped = 0;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < groups; ++i) {
        const auto result = qmse::optimize(data.subspan(i * width, width), options);
        if (result.status != qmse::Status::ok || !(result.best.mse <= result.baseline.mse)) {
            std::fprintf(stderr, "Invalid result at group %zu\n", i);
            return false;
        }
        baseline += result.baseline.mse;
        optimized += result.best.mse;
        evaluations += static_cast<std::size_t>(result.evaluations);
        capped += !result.converged;
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    const double rate = double(groups) / elapsed.count();
    const double gain = 10.0 * std::log10(baseline / optimized);
    std::printf("%-7s %-5s %4d %10.0f %9.1f %8.2f %8.2f %8.3f %6zu\n",
                options.method == qmse::Method::brent ? "Brent" : "Golden",
                options.mode == qmse::Mode::symmetric ? "sym" : "asym",
                options.bits, rate, 1e9 / rate, double(evaluations) / groups,
                100.0 * (1.0 - optimized / baseline), gain, capped);
    return optimized < baseline && capped == 0;
}

} // namespace

int main(int argc, char** argv) {
    qmse::Options options;
    if (argc == 2 && std::string_view(argv[1]) == "--scalar") {
        options.backend = qmse::Backend::scalar;
    } else if (argc != 1) {
        std::fprintf(stderr, "Usage: mse_search_bench [--scalar]\n");
        return 2;
    }
    const auto data = dataset();
    const auto warmup = qmse::optimize(std::span(data).first(width), options);
    if (warmup.status != qmse::Status::ok) return 1;
    std::printf("%zu groups per row, G=%zu, Laplace, %s, single thread\n",
                groups, width, warmup.backend == qmse::Backend::avx2 ? "AVX2" : "scalar");
    std::puts("method  mode  bits   groups/s  ns/group    evals   drop%  SQNR dB capped");
    for (auto method : {qmse::Method::brent, qmse::Method::golden_section}) {
        options.method = method;
        for (auto mode : {qmse::Mode::symmetric, qmse::Mode::asymmetric}) {
            options.mode = mode;
            for (int bits : {2, 3, 4}) {
                options.bits = bits;
                if (!::measure(data, options)) return 1;
            }
        }
    }
}
