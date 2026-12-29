#pragma once

#include "xmm_lut/blocks.hpp"

#include <limits>
#include <span>

namespace xmm_lut {

enum class Backend { scalar, gpr, direct_xmm };
enum class Dot { automatic, avx2, avx_vnni };
enum class Status { ok, invalid_shape, size_mismatch, unsupported };

struct CpuFeatures {
    bool avx2;
    bool avx_vnni;
};

CpuFeatures cpu_features() noexcept;

inline constexpr std::size_t max_tokens = 8;
inline constexpr std::size_t max_blocks_per_row =
    std::numeric_limits<std::int32_t>::max() / (block_size * 255);

struct Shape {
    std::size_t rows;
    std::size_t blocks_per_row;
    std::size_t tokens;
};

struct Result {
    std::int32_t sum;
    float scaled;
};

struct Options {
    Backend backend = Backend::direct_xmm;
    Dot dot = Dot::automatic;
    float scale = 1.0f;
};

// W[row, block], X[token, block], Y[row, token], all contiguous.
// Output must not overlap either input. Errors leave output untouched.
// Automatic mode falls back to scalar when AVX2 is unavailable.
template<std::size_t N>
Status gemv(Shape shape, std::span<const PackedBlock<N>> weights,
            std::span<const Q8> activations, std::span<Result> output,
            Options options = {}) noexcept;

} // namespace xmm_lut
