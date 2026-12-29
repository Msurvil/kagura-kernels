#pragma once

#include "../tests/fixture.hpp"

#include <array>

namespace benchmark {

using namespace dual_moe;

// Dense, distinct routes. Count one packed matrix, one input and one output
// per logical GEMV. This is effective throughput, including any cache hits.
inline void report(Shape s, double seconds) {
    const std::size_t weights = s.n_core * mx_matrix_bytes +
                                (s.experts - s.n_core) * iq_matrix_bytes;
    const std::size_t vectors = std::size_t(s.routes) * (hidden + intermediate) * sizeof(float);
    const double bytes = double(weights + vectors) * s.m;
    std::printf("%-4s M=%d routes=%d MX=%d IQ=%d  %10.2f us  %8.3f GB/s\n",
                s.projection == Projection::up ? "up" : "down",
                s.m, s.routes, s.n_core, s.experts - s.n_core, seconds * 1e6,
                bytes / seconds * 1e-9);
}

constexpr auto cases(int routes) {
    return std::array{
        Shape{1, routes, routes, routes},
        Shape{1, routes, routes, 0},
        Shape{1, routes, routes, routes / 2},
        Shape{1, routes, routes, routes / 2, Projection::down},
        Shape{8, routes, routes, routes / 2}
    };
}

} // namespace benchmark
