#include "data_minhash_lsh_dedup/bloom_filter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace data_minhash_lsh_dedup {

namespace {
constexpr std::uint64_t block_mix(std::uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
}  // namespace

BloomFilter::BloomFilter(std::size_t expected_items, double false_positive_rate) {
  if (false_positive_rate <= 0.0 || false_positive_rate >= 1.0) {
    throw std::invalid_argument("Bloom false-positive rate must be in (0,1)");
  }
  const double bits = std::max(512.0, -static_cast<double>(std::max<std::size_t>(1, expected_items)) *
                                         std::log(false_positive_rate) /
                                         (std::log(2.0) * std::log(2.0)));
  const std::size_t required_blocks = static_cast<std::size_t>(std::ceil(bits / 512.0));
  block_count_ = 1;
  while (block_count_ < required_blocks && block_count_ <= (std::numeric_limits<std::size_t>::max() / 2)) {
    block_count_ <<= 1;
  }
  probes_ = static_cast<std::uint32_t>(std::clamp(
      std::ceil(-std::log(false_positive_rate) / std::log(2.0)), 1.0, 32.0));
  blocks_ = std::make_unique<Block[]>(block_count_);
}

std::size_t BloomFilter::block_index(Hash128 value) const noexcept {
  return static_cast<std::size_t>(block_mix(value.lo ^ std::rotl(value.hi, 23))) & (block_count_ - 1);
}

std::uint32_t BloomFilter::bit_index(Hash128 value, std::uint32_t probe) const noexcept {
  const std::uint64_t step = value.hi | 1ULL;
  return static_cast<std::uint32_t>((value.lo + step * probe) & 511ULL);
}

void BloomFilter::insert(Hash128 value) noexcept {
  Block& block = blocks_[block_index(value)];
  for (std::uint32_t probe = 0; probe < probes_; ++probe) {
    const std::uint32_t bit = bit_index(value, probe);
    block.words[bit >> 6] |= 1ULL << (bit & 63U);
  }
  ++inserted_;
}

bool BloomFilter::possibly_contains(Hash128 value) const noexcept {
  const Block& block = blocks_[block_index(value)];
  for (std::uint32_t probe = 0; probe < probes_; ++probe) {
    const std::uint32_t bit = bit_index(value, probe);
    if ((block.words[bit >> 6] & (1ULL << (bit & 63U))) == 0) return false;
  }
  return true;
}

double BloomFilter::theoretical_false_positive_rate() const noexcept {
  const double m = static_cast<double>(bit_count());
  const double n = static_cast<double>(inserted_);
  const double k = static_cast<double>(probes_);
  return std::pow(1.0 - std::exp(-k * n / m), k);
}

}  // namespace data_minhash_lsh_dedup
