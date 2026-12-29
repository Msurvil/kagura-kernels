// SPDX-License-Identifier: MIT
#include "fixture.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <string_view>

namespace fs = fused_swiglu;
using fixtures::Routing;

namespace {
template<class Operation>
double measure(int iterations, Operation operation) {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    for (int n = 0; n < iterations; ++n) {
        if (!operation()) throw std::runtime_error("invalid benchmark arguments");
    }
    return std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / iterations;
}

int parse(std::string_view arg) {
    int value = 0;
    const auto end = arg.data() + arg.size();
    const auto result = std::from_chars(arg.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end ? value : 0;
}
} // namespace

int main(int argc, char** argv) {
    fs::Shape s;
    if (argc > 1) s.m = parse(argv[1]);
    const int iterations = argc > 2 ? parse(argv[2]) : 3;
    if (argc > 3 || !s.valid() || iterations <= 0) {
        std::fprintf(stderr, "usage: bench_fused_swiglu [M=1..8] [iterations>0]\n");
        return 2;
    }

    fixtures::Data data(s);
    std::vector<float> inter(s.inter_size()), baseline(s.io_size()), result(s.io_size());
    std::printf("CPU  H=%d I=%d M=%d iterations=%d\n", s.h, s.i, s.m, iterations);
    for (const auto r : {Routing::core, Routing::dynamic}) {
        const auto plan = data.plan(s, r);
        const auto run_two = [&] { return fs::unfused(plan, data.x, inter, baseline); };
        const auto run_one = [&] { return fs::fused(plan, data.x, result); };
        if (!run_two() || !run_one() || baseline != result) return 1;
        const double two = measure(iterations, run_two);
        const double one = measure(iterations, run_one);
        const double bytes = double(3 * s.matrix_blocks() * s.m) *
                             (r == Routing::core ? sizeof(fs::BlockIQ2XXS) : sizeof(fs::BlockIQ1S));
        std::printf("%-7s  unfused %.2f us  fused %.2f us  %.3fx  packed %.3f GB/s  cosine %.8f\n",
                    r == Routing::core ? "IQ2_XXS" : "IQ1_S", two, one, two / one,
                    bytes / (one * 1000.), fixtures::min_cosine(baseline, result, s.h));
    }
}
