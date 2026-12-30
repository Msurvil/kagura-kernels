#include <lora/merge.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {

using std::size_t;
constexpr size_t dim = 2048;
constexpr size_t rank = 16;
constexpr size_t count = 3;
using Matrix = std::vector<float>;

struct Generator {
    std::uint64_t state = 20261229;
    float next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return float(state >> 40) * 0x1p-23f - 1;
    }
};

// Measure residuals from the actual FP32 factors independently of the SVD.
double residual(const Matrix& target, const Matrix& a, const Matrix& b) {
    double err = 0, norm = 0;
    std::array<double, dim> row;
    for (size_t i = 0; i < dim; ++i) {
        row.fill(0);
        for (size_t h = 0; h < rank; ++h) {
            const double weight = b[i * rank + h];
            for (size_t j = 0; j < dim; ++j) row[j] += weight * a[h * dim + j];
        }
        for (size_t j = 0; j < dim; ++j) {
            const double actual = target[i * dim + j], diff = row[j] - actual;
            err += diff * diff;
            norm += actual * actual;
        }
    }
    return std::sqrt(err / norm);
}

} // namespace

int main(int argc, char** argv) {
    lora::Options options;
    size_t runs = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--randomized") options.solver = lora::Solver::Randomized;
        else if (arg == "--runs" && i + 1 < argc) {
            const std::string_view token(argv[++i]);
            auto end = token.data() + token.size();
            auto parsed = std::from_chars(token.data(), end, runs);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !runs) return 2;
        } else {
            std::puts("Usage: lora_merge_bench [--randomized] [--runs N]");
            return 2;
        }
    }

    Generator gen;
    std::array<Matrix, count> as, bs;
    std::array<lora::Adapter<float>, count> inputs;
    for (size_t k = 0; k < count; ++k) {
        as[k].resize(rank * dim);
        bs[k].resize(dim * rank);
        for (auto& value : as[k]) value = gen.next();
        for (auto& value : bs[k]) value = gen.next();
        inputs[k] = {as[k], bs[k], rank, double(rank)};
    }
    std::printf("FP32  3 x 2048x2048  r_in=r_out=16  %s  %s  median of %zu\n",
                lora::avx2_available() ? "AVX2/FMA" : "scalar",
                options.solver == lora::Solver::Exact ? "exact" : "randomized", runs);
    std::puts("Method          ms    merges/s   norm ratio    rel error   scratch MiB");
    Matrix a(rank * dim), b(dim * rank), target(dim * dim);
    using Clock = std::chrono::steady_clock;
    std::vector<double> timings(runs);
    constexpr std::array names{"Linear", "TIES", "DARE", "SLERP"};
    size_t index = 0;
    for (auto method : {lora::Method::Linear, lora::Method::TIES,
                        lora::Method::DARE, lora::Method::SLERP}) {
        options.method = method;
        lora::Workspace<float> work({dim, dim, rank}, inputs, options);
        lora::Report report{};
        for (auto& elapsed : timings) {
            const auto start = Clock::now();
            report = work.merge(inputs, a, b);
            elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
        std::sort(timings.begin(), timings.end());
        const double ms = 0.5 * (timings[runs / 2] + timings[(runs - 1) / 2]);
        work.delta(inputs, target);
        const double error = ::residual(target, a, b);
        std::printf("%-7s %10.3f %11.3f %12.7f %12.7f %13.2f\n", names[index++], ms, 1000 / ms,
                    report.explained_energy, error, double(work.scratch_bytes()) / (1024 * 1024));
        std::fflush(stdout);
        const double sum = error * error + report.explained_energy * report.explained_energy;
        if (!std::isfinite(sum) || std::abs(sum - 1) > 1e-5) return 1;
    }
}
