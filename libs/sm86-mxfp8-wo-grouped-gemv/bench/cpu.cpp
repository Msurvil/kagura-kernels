// SPDX-License-Identifier: MIT
#include "report.hpp"

#include <chrono>

int main() try {
    using Clock = std::chrono::steady_clock;
    bench::header();
    for (int m = 1; m <= 8; ++m) {
        test::Data data({m});
        data.randomize();
        const auto p = data.view();
        const auto run = [&](bool fused) {
            if (!(fused ? mxfp8::fused_cpu(p)
                        : mxfp8::unfused_cpu(p, data.scratch.data(), data.scratch.size()))) {
                throw std::runtime_error("Invalid CPU benchmark buffers");
            }
        };
        run(true);
        const auto expected = data.y;
        std::fill(data.y.begin(), data.y.end(), 0.0f);
        run(false);
        bench::verify(expected, data.y);
        bench::report(p.shape, [&](bool fused) {
            const auto start = Clock::now();
            run(fused);
            return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        });
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
