#include "data_minhash_lsh_dedup/hash.hpp"

namespace data_minhash_lsh_dedup {
namespace {

constexpr std::uint64_t mix64(std::uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

}  // namespace

std::uint64_t hash64(std::span<const std::byte> bytes, std::uint64_t seed) noexcept {
  std::uint64_t state = seed ^ (static_cast<std::uint64_t>(bytes.size()) *
                                0x9e3779b97f4a7c15ULL);
  for (const std::byte byte : bytes) {
    state ^= static_cast<std::uint8_t>(byte);
    state *= 0x100000001b3ULL;
    state = std::rotl(state, 13);
  }
  return mix64(state);
}

Hash128 hash128(std::span<const std::byte> bytes) noexcept {
  const std::uint64_t lo = hash64(bytes, 0x517cc1b727220a95ULL);
  const std::uint64_t hi = hash64(bytes, 0xd1b54a32d192ed03ULL ^ lo);
  return {lo, hi};
}

}  // namespace data_minhash_lsh_dedup
