#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace vnni_iq {

inline constexpr std::size_t block_size = 256;
inline constexpr std::size_t max_m = 8;

// Standard ggml block layouts. Weight d holds the bits of an IEEE binary16.
struct iq2_s {
    std::uint16_t d;
    std::uint8_t qs[64];
    std::uint8_t qh[8];
    std::uint8_t scales[8];
};

struct iq3_xxs {
    std::uint16_t d;
    std::uint8_t qs[96];
};

struct q8_k {
    float d;
    std::int8_t qs[block_size];
    std::int16_t bsums[16];
};

static_assert(sizeof(iq2_s) == 82 && offsetof(iq2_s, qh) == 66 && offsetof(iq2_s, scales) == 74);
static_assert(sizeof(iq3_xxs) == 98 && offsetof(iq3_xxs, qs) == 2);
static_assert(sizeof(q8_k) == 292 && offsetof(q8_k, qs) == 4 && offsetof(q8_k, bsums) == 260);

enum class backend { automatic, scalar, avx2, avx_vnni };
enum class row_tile { one = 1, two = 2 };
enum class status { ok, invalid_options, invalid_shape, unsupported_backend };

struct options {
    std::size_t m = 5;
    row_tile tile = row_tile::two;
    backend isa = backend::automatic;
};

[[nodiscard]] backend best_backend() noexcept;
[[nodiscard]] bool supported(backend isa) noexcept;

// Contiguous weights[rows][blocks], x[m][blocks], output[m][rows].
// Output must be disjoint from both inputs. Sizes must match exactly.
// Errors leave output untouched. Zero blocks produce zero output.
[[nodiscard]] status gemv(std::span<const iq2_s> weights, std::span<const q8_k> x,
                          std::span<float> output, options opts = {}) noexcept;
[[nodiscard]] status gemv(std::span<const iq3_xxs> weights, std::span<const q8_k> x,
                          std::span<float> output, options opts = {}) noexcept;

} // namespace vnni_iq
