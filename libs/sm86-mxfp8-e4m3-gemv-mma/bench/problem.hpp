// SPDX-License-Identifier: MIT
#pragma once

#include "mxfp8/mxfp8.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace bench {

struct Problem {
    std::vector<mxfp8::BFloat16> x;
    std::vector<mxfp8::BlockMXFP8> w;
    std::vector<mxfp8::BFloat16> dense;

    Problem(int n, int k) : x(128 * k), w(n * (k / 32)), dense(n * k) {
        unsigned state = 42;
        auto next = [&] {
            state = state * 1664525u + 1013904223u;
            return float(int(state >> 16) - 32768) / 32768.0f;
        };
        for (auto& a : x) a = mxfp8::to_bf16(next());
        for (std::size_t i = 0; i < w.size(); ++i) {
            std::array<float, 32> row{};
            for (auto& v : row) v = next();
            w[i] = mxfp8::quantize(row);
            mxfp8::dequantize_bf16(w[i], std::span<mxfp8::BFloat16, 32>(dense.data() + i * 32, 32));
        }
        const auto plain = dense.size() * sizeof(dense[0]);
        const auto mx = w.size() * sizeof(w[0]);
        std::printf("N=%d K=%d  weight bytes BF16=%zu MXFP8=%zu  reduction=%.4f%%\n",
                    n, k, plain, mx, 100.0 * (1.0 - double(mx) / double(plain)));
        std::puts("    M    BF16 us    MXFP8 us   BF16 GB/s  MXFP8 GB/s   BF16/MX  checksum");
    }

    void report(int m, double bf_us, double mx_us,
                const std::vector<float>& a, const std::vector<float>& b) const {
        double checksum = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || a[i] != b[i]) {
                std::fprintf(stderr, "Output mismatch at %zu (%g vs %g)\n", i, a[i], b[i]);
                std::exit(1);
            }
            checksum += a[i];
        }
        // Effective weight GB/s counts one copy of W, irrespective of cache reuse.
        std::printf("%5d %10.2f %11.2f %11.3f %11.3f %9.3f %9.3f\n", m, bf_us, mx_us,
                    double(dense.size() * sizeof(dense[0])) / (bf_us * 1000.0),
                    double(w.size() * sizeof(w[0])) / (mx_us * 1000.0), bf_us / mx_us, checksum);
    }
};

}  // namespace bench
