// SPDX-License-Identifier: MIT
#include "sparse24.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using std::size_t;
using std::vector;
#ifdef SPARSE24_WITH_AVX2
void dense_avx2(size_t, size_t, const float*, const float*, float*) noexcept;
#endif

namespace {
constexpr size_t n = 4096;
constexpr size_t trials = 15;
constexpr sparse24::Shape shape{n, n};

void check(sparse24::Status result) {
    if (result != sparse24::Status::Ok) {
        std::fprintf(stderr, "sparse24 error %d\n", static_cast<int>(result));
        std::exit(EXIT_FAILURE);
    }
}

void dense_scalar(size_t m, const float* w, const float* x, float* y) {
    for (size_t j = 0; j < m; ++j) {
        for (size_t r = 0; r < n; ++r) {
            float value = 0;
            for (size_t k = 0; k < n; ++k)
                value = std::fma(w[r * n + k], x[j * n + k], value);
            y[j * n + r] = value;
        }
    }
}

double time_ms(auto&& fn) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    fn();
    return std::chrono::duration<double, std::milli>(clock::now() - start).count();
}

double median(std::array<double, trials> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}
} // namespace

int main() {
    const auto size = sparse24::compressed_size(shape);
    const bool simd = sparse24::avx2_available();
    vector<float> dense(n * n), w(size.weights), x(8 * n);
    vector<std::uint8_t> meta(size.metadata);
    std::mt19937 random(24);
    auto sample = [&] { return static_cast<float>(random() >> 8) * 0x1p-23f - 1.0f; };
    std::generate(dense.begin(), dense.end(), sample);
    std::generate(x.begin(), x.end(), sample);
    check(sparse24::compress_24_f32(shape, dense, w, meta));
    check(sparse24::decompress_24_f32(shape, w, meta, dense));
    if (simd) {
        vector<float> blocked(dense.size());
        for (size_t row = 0; row < n; row += 8)
            for (size_t k = 0; k < n; ++k)
                for (size_t r = 0; r < 8; ++r)
                    blocked[row * n + k * 8 + r] = dense[(row + r) * n + k];
        dense.swap(blocked);
    }

    std::printf("%zux%zu FP32, %s, median of %zu calls, one thread\n",
                n, n, simd ? "AVX2/FMA" : "scalar", trials);
    std::puts(" M   dense ms   dense GB/s   sparse ms   sparse GB/s   speedup");
    for (size_t m : {1u, 4u, 8u}) {
        vector<float> d(m * n), y(m * n);
        const auto dense_call = [&] {
#ifdef SPARSE24_WITH_AVX2
            if (simd) return dense_avx2(n, m, dense.data(), x.data(), d.data());
#endif
            dense_scalar(m, dense.data(), x.data(), d.data());
        };
        const auto sparse_call = [&] {
            check(sparse24::gemv_sparse_24_f32(shape, m, w, meta, x, y));
        };
        std::array<double, trials> dt{}, st{};
        dense_call();
        sparse_call();
        for (size_t i = 0; i < trials; ++i) {
            if (i % 2 == 0) {
                dt[i] = time_ms(dense_call);
                st[i] = time_ms(sparse_call);
            } else {
                st[i] = time_ms(sparse_call);
                dt[i] = time_ms(dense_call);
            }
            if (std::memcmp(d.data(), y.data(), m * n * sizeof(float)) != 0) {
                std::fprintf(stderr, "GEMV mismatch at M=%zu\n", m);
                return EXIT_FAILURE;
            }
        }
        const double td = median(dt), ts = median(st);
        const size_t xy = 2 * m * n * sizeof(float);
        const auto dense_bytes = static_cast<double>(dense.size() * sizeof(float) + xy);
        const auto sparse_bytes = static_cast<double>(w.size() * sizeof(float) + meta.size() + xy);
        std::printf("%2zu   %8.3f   %10.2f   %9.3f   %11.2f   %6.2fx\n", m,
                    td, dense_bytes / (td * 1e6), ts, sparse_bytes / (ts * 1e6), td / ts);
    }
}
