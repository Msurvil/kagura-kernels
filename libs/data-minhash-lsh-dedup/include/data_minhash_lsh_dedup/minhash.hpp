#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace data_minhash_lsh_dedup {

inline constexpr std::size_t kSignatureLanes = 128;

struct MinHashSignature {
  std::array<std::uint32_t, kSignatureLanes> lanes{};
  friend bool operator==(const MinHashSignature&, const MinHashSignature&) = default;
};

class MinHasher {
 public:
  explicit MinHasher(std::size_t shingle_size = 5,
                     std::uint64_t seed = 0x243f6a8885a308d3ULL);

  [[nodiscard]] MinHashSignature compute_scalar(std::string_view document) const noexcept;
  [[nodiscard]] MinHashSignature compute_avx2(std::string_view document) const noexcept;
  [[nodiscard]] MinHashSignature compute(std::string_view document) const noexcept;
  [[nodiscard]] std::size_t shingle_size() const noexcept { return shingle_size_; }

  [[nodiscard]] static double similarity(const MinHashSignature& a,
                                         const MinHashSignature& b) noexcept;

 private:
  std::array<std::uint32_t, kSignatureLanes> permutation_seeds_{};
  std::size_t shingle_size_{};
};

}  // namespace data_minhash_lsh_dedup
