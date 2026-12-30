#include "data_minhash_lsh_dedup/minhash.hpp"

#include "data_minhash_lsh_dedup/hash.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace data_minhash_lsh_dedup {
namespace {

constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

constexpr std::uint32_t mix32(std::uint32_t x) noexcept {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  return x ^ (x >> 16);
}

}  // namespace

MinHasher::MinHasher(std::size_t shingle_size, std::uint64_t seed)
    : shingle_size_(shingle_size) {
  if (shingle_size_ == 0) throw std::invalid_argument("shingle size must be positive");
  for (std::size_t i = 0; i < kSignatureLanes; ++i) {
    permutation_seeds_[i] = static_cast<std::uint32_t>(splitmix64(seed + i));
  }
}

MinHashSignature MinHasher::compute_scalar(std::string_view document) const noexcept {
  MinHashSignature result;
  result.lanes.fill(std::numeric_limits<std::uint32_t>::max());
  if (document.size() < shingle_size_) return result;
  std::uint32_t rolling = 0;
  std::uint32_t power = 1;
  for (std::size_t i = 0; i < shingle_size_; ++i) {
    rolling = rolling * 257U + static_cast<unsigned char>(document[i]) + 1U;
    if (i + 1 < shingle_size_) power *= 257U;
  }
  for (std::size_t offset = 0; offset + shingle_size_ <= document.size(); ++offset) {
    const std::uint32_t base = mix32(rolling ^ static_cast<std::uint32_t>(shingle_size_));
    for (std::size_t lane = 0; lane < kSignatureLanes; ++lane) {
      result.lanes[lane] = std::min(result.lanes[lane], mix32(base + permutation_seeds_[lane]));
    }
    if (offset + shingle_size_ < document.size()) {
      rolling -= (static_cast<unsigned char>(document[offset]) + 1U) * power;
      rolling = rolling * 257U + static_cast<unsigned char>(document[offset + shingle_size_]) + 1U;
    }
  }
  return result;
}

MinHashSignature MinHasher::compute_avx2(std::string_view document) const noexcept {
#if defined(__AVX2__)
  MinHashSignature result;
  result.lanes.fill(std::numeric_limits<std::uint32_t>::max());
  if (document.size() < shingle_size_) return result;
  const __m256i shift16 = _mm256_set1_epi32(16);
  const __m256i shift15 = _mm256_set1_epi32(15);
  const __m256i mul_a = _mm256_set1_epi32(static_cast<int>(0x7feb352dU));
  const __m256i mul_b = _mm256_set1_epi32(static_cast<int>(0x846ca68bU));
  std::uint32_t rolling = 0;
  std::uint32_t power = 1;
  for (std::size_t i = 0; i < shingle_size_; ++i) {
    rolling = rolling * 257U + static_cast<unsigned char>(document[i]) + 1U;
    if (i + 1 < shingle_size_) power *= 257U;
  }
  for (std::size_t offset = 0; offset + shingle_size_ <= document.size(); ++offset) {
    const std::uint32_t base = mix32(rolling ^ static_cast<std::uint32_t>(shingle_size_));
    const __m256i base_vec = _mm256_set1_epi32(static_cast<int>(base));
    for (std::size_t lane = 0; lane < kSignatureLanes; lane += 8) {
      const __m256i seeds = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(permutation_seeds_.data() + lane));
      __m256i x = _mm256_add_epi32(base_vec, seeds);
      x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
      x = _mm256_mullo_epi32(x, mul_a);
      x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 15));
      x = _mm256_mullo_epi32(x, mul_b);
      x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
      __m256i current = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(result.lanes.data() + lane));
      current = _mm256_min_epu32(current, x);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(result.lanes.data() + lane), current);
    }
    if (offset + shingle_size_ < document.size()) {
      rolling -= (static_cast<unsigned char>(document[offset]) + 1U) * power;
      rolling = rolling * 257U + static_cast<unsigned char>(document[offset + shingle_size_]) + 1U;
    }
  }
  return result;
#else
  return compute_scalar(document);
#endif
}

MinHashSignature MinHasher::compute(std::string_view document) const noexcept {
  return compute_avx2(document);
}

double MinHasher::similarity(const MinHashSignature& a, const MinHashSignature& b) noexcept {
  std::size_t equal = 0;
  for (std::size_t i = 0; i < kSignatureLanes; ++i) equal += a.lanes[i] == b.lanes[i];
  return static_cast<double>(equal) / static_cast<double>(kSignatureLanes);
}

}  // namespace data_minhash_lsh_dedup
