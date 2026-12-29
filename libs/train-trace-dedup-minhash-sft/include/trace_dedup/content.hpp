#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace trace_dedup {

enum class Comments { mixed, slash, hash, none };

// The output buffer must be disjoint from input. Twice the input length suffices.
// Throws std::length_error for insufficient storage.
[[nodiscard]] std::string_view normalize_into(std::string_view input, std::span<char> output,
                                              Comments comments = Comments::mixed);
[[nodiscard]] std::string normalize(std::string_view input, Comments comments = Comments::mixed);

using Digest = std::array<std::uint8_t, 32>;
[[nodiscard]] std::uint64_t hash64(std::string_view bytes, std::uint64_t seed = 0) noexcept;
[[nodiscard]] Digest sha256(std::string_view bytes) noexcept;

} // namespace trace_dedup
