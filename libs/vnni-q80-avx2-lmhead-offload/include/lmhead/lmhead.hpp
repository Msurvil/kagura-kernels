// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace lmhead {

inline constexpr std::size_t hidden_size = 5120;
inline constexpr std::size_t block_size = 32;
inline constexpr std::size_t blocks_per_row = hidden_size / block_size;
inline constexpr std::size_t top_k = 64;
inline constexpr std::size_t max_batch = 8;
inline constexpr std::size_t max_vocab = 131072;
inline constexpr std::size_t max_threads = 256;

// Native-endian IEEE binary16 scale followed by 32 signed codes.
struct Q8_0 {
    std::uint16_t scale;
    std::int8_t codes[block_size];
};
static_assert(sizeof(Q8_0) == 34 && offsetof(Q8_0, codes) == 2);

struct BF16 {
    std::uint16_t bits;

    [[nodiscard]] constexpr float value() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};
static_assert(sizeof(BF16) == 2);

[[nodiscard]] constexpr float decode_scale(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const auto exponent = (bits >> 10) & 31u;
    const auto fraction = static_cast<std::uint32_t>(bits & 1023u);
    if (exponent == 0) {
        const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -magnitude : magnitude;
    }
    const auto biased = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (biased << 23) | (fraction << 13));
}

struct Token {
    std::uint32_t id;
    float logit;
};

struct Result {
    std::array<Token, top_k> top;  // Higher logit first, smaller ID first on ties.
    double logsumexp;              // Includes all V logits.
};

enum class Backend { automatic, scalar, avx2, avx_vnni };
enum class Status { ok, invalid_shape, non_finite };

[[nodiscard]] bool available(Backend backend) noexcept;

// The caller is one of 'threads' workers. Construction allocates scratch and
// starts persistent threads. Invalid thread counts or ISAs throw invalid_argument.
class Projector {
public:
    explicit Projector(std::size_t threads = 1, Backend backend = Backend::automatic);
    ~Projector();
    Projector(const Projector&) = delete;
    Projector& operator=(const Projector&) = delete;

    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] std::size_t threads() const noexcept;

    // Contiguous row-major weights [V,H], states [M,H], output [M].
    // Q8_0 spans count blocks. V (64..131072) is inferred from weights
    // and M (1..8) from output. Float states are never requantized.
    // No allocations. Calls on one instance serialize. Errors leave output intact.
    [[nodiscard]] Status project(std::span<const Q8_0> weights,
                                 std::span<const float> states, std::span<Result> output);
    [[nodiscard]] Status project(std::span<const BF16> weights,
                                 std::span<const float> states, std::span<Result> output);
    [[nodiscard]] Status project(std::span<const Q8_0> weights,
                                 std::span<const Q8_0> states, std::span<Result> output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lmhead
