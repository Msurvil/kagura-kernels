#include "data_minhash_lsh_dedup/bloom_filter.hpp"
#include "data_minhash_lsh_dedup/minhash.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace data_minhash_lsh_dedup;

int main() {
  constexpr std::size_t document_count = 2000;
  constexpr std::size_t document_size = 4096;
  std::vector<std::string> documents;
  documents.reserve(document_count);
  for (std::size_t i = 0; i < document_count; ++i) {
    std::string text(document_size, ' ');
    for (std::size_t j = 0; j < text.size(); ++j) text[j] = static_cast<char>('a' + ((i + j * 13) % 23));
    documents.push_back(std::move(text));
  }
  MinHasher hasher;
  volatile std::uint32_t sink = 0;
  const auto scalar_begin = std::chrono::steady_clock::now();
  for (const auto& document : documents) sink ^= hasher.compute_scalar(document).lanes[0];
  const auto scalar_end = std::chrono::steady_clock::now();
  const auto avx_begin = std::chrono::steady_clock::now();
  for (const auto& document : documents) sink ^= hasher.compute_avx2(document).lanes[0];
  const auto avx_end = std::chrono::steady_clock::now();

  BloomFilter filter(document_count);
  const auto bloom_begin = std::chrono::steady_clock::now();
  std::size_t hits = 0;
  for (std::size_t round = 0; round < 100; ++round) {
    for (const auto& document : documents) hits += filter.possibly_contains(hash128(document));
  }
  const auto bloom_end = std::chrono::steady_clock::now();
  const double bytes = static_cast<double>(document_count * document_size);
  const double scalar_seconds = std::chrono::duration<double>(scalar_end - scalar_begin).count();
  const double avx_seconds = std::chrono::duration<double>(avx_end - avx_begin).count();
  const double bloom_seconds = std::chrono::duration<double>(bloom_end - bloom_begin).count();
  std::cout << "minhash_scalar_MBps=" << bytes / scalar_seconds / 1e6
            << " minhash_scalar_docs_sec=" << document_count / scalar_seconds << '\n';
  std::cout << "minhash_avx2_MBps=" << bytes / avx_seconds / 1e6
            << " minhash_avx2_docs_sec=" << document_count / avx_seconds << '\n';
  std::cout << "bloom_lookup_Mops=" << (document_count * 100.0) / bloom_seconds / 1e6
            << " hits=" << hits << " sink=" << sink << '\n';
  return 0;
}
