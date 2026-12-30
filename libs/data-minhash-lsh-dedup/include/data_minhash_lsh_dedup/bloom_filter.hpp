#pragma once

#include "data_minhash_lsh_dedup/hash.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace data_minhash_lsh_dedup {

class BloomFilter {
 public:
  BloomFilter(std::size_t expected_items, double false_positive_rate = 1e-4);

  void insert(Hash128 value) noexcept;
  [[nodiscard]] bool possibly_contains(Hash128 value) const noexcept;
  [[nodiscard]] std::size_t block_count() const noexcept { return block_count_; }
  [[nodiscard]] std::size_t bit_count() const noexcept { return block_count_ * 512; }
  [[nodiscard]] double theoretical_false_positive_rate() const noexcept;

 private:
  struct alignas(64) Block {
    std::uint64_t words[8]{};
  };
  std::unique_ptr<Block[]> blocks_;
  std::size_t block_count_{};
  std::size_t inserted_{};
  std::uint32_t probes_{};

  [[nodiscard]] std::size_t block_index(Hash128 value) const noexcept;
  [[nodiscard]] std::uint32_t bit_index(Hash128 value, std::uint32_t probe) const noexcept;
};

}  // namespace data_minhash_lsh_dedup
