// SPDX-License-Identifier: MIT
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace iq1s {
inline constexpr std::size_t QK_K = 256;

// One little-endian IQ1_S wire block. d holds the bits of an IEEE binary16.
struct BlockIQ1S {
    std::uint16_t d;
    std::uint8_t qs[32];
    std::uint16_t qh[8];
};
static_assert(sizeof(BlockIQ1S) == 50 && offsetof(BlockIQ1S, qh) == 34);

struct Q8_K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[16];
};
static_assert(sizeof(Q8_K) == 292 && offsetof(Q8_K, bsums) == 260);

alignas(64) extern const std::int32_t pairs[2048];
static_assert(sizeof(pairs) == 8192);

constexpr float fp16_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign = (h & 0x8000u) << 16;
    const unsigned exponent = (h >> 10) & 31u;
    std::uint32_t fraction = h & 1023u;
    if (exponent == 0) {
        if (!fraction) return std::bit_cast<float>(sign);
        const unsigned shift = static_cast<unsigned>(std::countl_zero(fraction)) - 21u;
        return std::bit_cast<float>(sign | ((113u - shift) << 23) |
                                    (((fraction << shift) & 1023u) << 13));
    }
    const unsigned biased = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (biased << 23) | (fraction << 13));
}

constexpr std::size_t blocks_for(std::size_t columns) noexcept {
    return columns / QK_K + (columns % QK_K != 0);
}
void dequantize(const BlockIQ1S& block, std::span<float, QK_K> dst) noexcept;
// Quantize one finite token, padding the last block with zeros.
bool quantize(std::span<const float> src, std::span<Q8_K> dst) noexcept;

enum class Backend { automatic, scalar, avx2, avx_vnni };
enum class Rows { one, two };
bool supported(Backend backend) noexcept;
Backend best_backend() noexcept;
const char* name(Backend backend) noexcept;

struct MatrixView {
    std::span<const BlockIQ1S> blocks; // row-major, blocks_for(cols) per row
    std::size_t rows, cols;
};
struct ExpertView {
    MatrixView w13; // [2*I,H], alternating gate and up rows
    MatrixView w2;  // [H,I]
};
struct Scratch {
    std::span<Q8_K> quantized; // M * blocks_for(max(H,I)), reused for Down
    std::span<float> hidden;   // M * I
};

// Persistent workers. The calling thread participates. Use one caller at a time.
class Executor {
public:
    explicit Executor(std::size_t num_threads);
    ~Executor();
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;
    std::size_t num_threads() const noexcept;
    using Task = void (*)(void*, std::size_t first, std::size_t last) noexcept;
    void run(std::size_t tiles, Task task, void* context) noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Activations and outputs are token-major. All buffers are caller-owned.
// A false return signals invalid sizes, M, or an unavailable backend.
bool gemv_1row(MatrixView w, std::span<const Q8_K> x, std::size_t m,
               std::span<float> out, Backend backend = Backend::automatic,
               Executor* executor = nullptr) noexcept;
bool gemv_2row(MatrixView w, std::span<const Q8_K> x, std::size_t m,
               std::span<float> out, Backend backend = Backend::automatic,
               Executor* executor = nullptr) noexcept;
bool forward(ExpertView expert, std::span<const float> input, std::size_t m,
             Scratch scratch, std::span<float> out, Rows rows = Rows::two,
             Backend backend = Backend::automatic, Executor* executor = nullptr) noexcept;
} // namespace iq1s
