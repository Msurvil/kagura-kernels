// SPDX-License-Identifier: MIT
#pragma once
#include <dspark/dspark.hpp>
#include <bit>

namespace dspark::detail {

constexpr std::size_t block = 32;
constexpr std::size_t superblock = 256;

struct IQGroup {
    std::uint8_t low[4];
    std::uint16_t metadata; // 4 x 3 high index bits, 3 scale bits, 1 shift bit.
};
struct IQBlock {
    std::uint16_t scale;
    IQGroup group[8];
};
static_assert(sizeof(IQBlock) == 50);
using Grid = std::array<std::array<std::int8_t, 8>, 2048>;
extern const Grid grid;

inline unsigned index(const IQGroup& g, unsigned i) noexcept {
    return g.low[i] | (((g.metadata >> (3 * i)) & 7u) << 8);
}
inline int shift(const IQGroup& g) noexcept { return (g.metadata & 0x8000) ? -1 : 1; }
inline float factor(const IQGroup& g) noexcept {
    return float(1 + 2 * ((g.metadata >> 12) & 7)) * 0.125f;
}

// Synthetic weight scales are strictly positive normal binary16 values.
inline float expand_scale(std::uint16_t bits) noexcept {
    return std::bit_cast<float>((std::uint32_t(bits) << 13) + 0x38000000u);
}

struct Matrix {
    Format format;
    std::size_t rows, cols;
    // Q8_0 repacked for streaming, with binary16 scales expanded once.
    std::vector<std::int8_t> q8;
    std::vector<float> scales;
    std::vector<IQBlock> iq;
    std::vector<std::uint16_t> bf;
    Matrix(Format format, std::size_t rows, std::size_t cols, std::uint32_t& seed);
};

struct Activations {
    const float* fp = nullptr;
    alignas(64) std::array<std::int8_t, hidden> q8;
    alignas(64) std::array<float, hidden / block> scales;
    void prepare(const float* values, std::size_t n, bool quantize);
};

using Kernel = void (*)(const Matrix&, const Activations&, float*, std::size_t, std::size_t);
void scalar(const Matrix&, const Activations&, float*, std::size_t, std::size_t);
void avx2(const Matrix&, const Activations&, float*, std::size_t, std::size_t);
void vnni(const Matrix&, const Activations&, float*, std::size_t, std::size_t);
Backend resolve(Backend);
Kernel kernel(Backend);
StepResult select(std::span<const float> logits, std::size_t k, float temperature);

} // namespace dspark::detail
