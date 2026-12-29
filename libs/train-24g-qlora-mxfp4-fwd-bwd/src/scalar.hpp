#pragma once

#include "kernel.hpp"

namespace qlora::detail {
namespace {

// Each translation unit gets its own implementation so the portable fallback
// never calls a function built with the optional instruction set.
template<class Real>
struct Scalar {
    template<class T>
    static Real dot(const T* row, const Real* x, std::size_t size) noexcept {
        Real lanes[8]{};
        for (std::size_t j = 0; j < size; ++j)
            lanes[j % 8] = std::fma(static_cast<Real>(row[j]), x[j], lanes[j % 8]);
        return reduce_lanes(lanes);
    }

    template<class T>
    static void add(Real* out, const T* row, Real factor, std::size_t size) noexcept {
        for (std::size_t j = 0; j < size; ++j)
            out[j] = std::fma(static_cast<Real>(row[j]), factor, out[j]);
    }

    static void forward_row(const Block* row, const Real* x, std::size_t k,
                            std::size_t count, Real* sums) noexcept {
        Real accum[tile_size][8]{};
        for (std::size_t offset = 0; offset < k; offset += block_size) {
            const auto& block = row[offset / block_size];
            const Real scale = e8m0(block.scale);
            const auto width = std::min(k - offset, block_size);
            for (std::size_t j = 0; j < width; ++j) {
                const Real w = scale * static_cast<Real>(e2m1(block.code(j)));
                for (std::size_t t = 0; t < count; ++t) {
                    auto& lane = accum[t][j % 8];
                    lane = std::fma(w, x[t * k + offset + j], lane);
                }
            }
        }
        for (std::size_t t = 0; t < count; ++t)
            sums[t] = reduce_lanes(accum[t]);
    }

    static void backward_row(const Block* row, const Real* dy, Real* dx, std::size_t n,
                             std::size_t k, std::size_t count) noexcept {
        for (std::size_t offset = 0; offset < k; offset += block_size) {
            const auto& block = row[offset / block_size];
            const Real scale = e8m0(block.scale);
            const auto width = std::min(k - offset, block_size);
            for (std::size_t j = 0; j < width; ++j) {
                const Real w = scale * static_cast<Real>(e2m1(block.code(j)));
                for (std::size_t t = 0; t < count; ++t) {
                    auto& d = dx[t * k + offset + j];
                    d = std::fma(w, dy[t * n], d);
                }
            }
        }
    }
};

} // namespace
} // namespace qlora::detail
