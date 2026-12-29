// SPDX-License-Identifier: MIT
#include "problem.hpp"

#include <algorithm>
#include <chrono>

namespace {

void plain(const bench::Problem& problem, float* out, int m, int n, int k) {
    using mxfp8::from_bf16;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0;
            for (int p = 0; p < k; ++p)
                sum += from_bf16(problem.x[i * k + p]) * from_bf16(problem.dense[j * k + p]);
            out[i * n + j] = sum;
        }
    }
}

template<class Run>
double median_us(Run run) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 5> times{};
    run();
    for (auto& t : times) {
        const auto start = Clock::now();
        run();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}
}  // namespace

int main() {
    constexpr int n = 128, k = 512;
    std::puts("CPU scalar reference, median of 5, effective weight bandwidth");
    const bench::Problem problem(n, k);
    for (int m : {1, 4, 8, 128}) {
        std::vector<float> a(m * n), b(m * n);
        const auto bf_us = median_us([&] { plain(problem, a.data(), m, n, k); });
        const auto mx_us = median_us([&] {
            if (!mxfp8::reference_gemm(problem.x.data(), problem.w.data(), b.data(), m, n, k))
                std::exit(1);
        });
        problem.report(m, bf_us, mx_us, a, b);
    }
}
