#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace data_minhash_lsh_dedup {

struct Hash128 {
  std::uint64_t lo{};
  std::uint64_t hi{};
  friend constexpr bool operator==(const Hash128&, const Hash128&) = default;
};

struct Hash128Hasher {
  std::size_t operator()(Hash128 value) const noexcept {
    return static_cast<std::size_t>(value.lo ^ std::rotl(value.hi, 17));
  }
};

std::uint64_t hash64(std::span<const std::byte> bytes,
                     std::uint64_t seed = 0x9e3779b97f4a7c15ULL) noexcept;
Hash128 hash128(std::span<const std::byte> bytes) noexcept;

inline std::uint64_t hash64(std::string_view text,
                            std::uint64_t seed = 0x9e3779b97f4a7c15ULL) noexcept {
  return hash64(std::as_bytes(std::span{text.data(), text.size()}), seed);
}

inline Hash128 hash128(std::string_view text) noexcept {
  return hash128(std::as_bytes(std::span{text.data(), text.size()}));
}

}  // namespace data_minhash_lsh_dedup
