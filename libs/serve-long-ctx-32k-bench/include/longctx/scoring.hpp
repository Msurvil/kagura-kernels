#pragma once

#include <cstddef>
#include <span>

namespace longctx {

inline constexpr std::size_t block_tokens = 64;

constexpr std::size_t block_count(std::size_t tokens) noexcept {
    return tokens / block_tokens + (tokens % block_tokens != 0);
}

enum class Backend { automatic, scalar, avx2 };

bool avx2_available() noexcept;

// One unscaled dot product per row. The output must not overlap the inputs.
void score_rows(std::span<const float> query, std::span<const float> rows,
                std::span<float> scores, Backend backend = Backend::automatic);

} // namespace longctx
