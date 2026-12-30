#pragma once

#include "data_minhash_lsh_dedup/bloom_filter.hpp"
#include "data_minhash_lsh_dedup/minhash.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace data_minhash_lsh_dedup {

class UnionFind {
 public:
  explicit UnionFind(std::size_t count = 0);
  std::size_t add();
  std::size_t find(std::size_t value) noexcept;
  void unite(std::size_t a, std::size_t b) noexcept;
  [[nodiscard]] std::size_t size() const noexcept { return parent_.size(); }

 private:
  std::vector<std::size_t> parent_;
  std::vector<std::uint8_t> rank_;
};

struct DedupConfig {
  std::size_t expected_documents = 1'000'000;
  double bloom_false_positive_rate = 1e-4;
  std::size_t shingle_size = 5;
  std::size_t bands = 32;
  std::size_t rows_per_band = 4;
  double jaccard_threshold = 0.85;
  std::uint64_t seed = 0x243f6a8885a308d3ULL;
};

struct DocumentRecord {
  std::uint64_t hash64{};
  Hash128 hash128{};
  MinHashSignature signature{};
};

class Deduplicator {
 public:
  explicit Deduplicator(DedupConfig config = {});

  // Returns the zero-based document id. Input text is consumed synchronously.
  std::size_t add(std::string_view document);
  std::vector<std::size_t> add_chunk(std::span<const std::string_view> documents);
  void finish();
  [[nodiscard]] std::size_t document_count() const noexcept { return records_.size(); }
  [[nodiscard]] std::size_t representative(std::size_t document_id);
  [[nodiscard]] std::vector<std::size_t> representatives();
  [[nodiscard]] const DocumentRecord& record(std::size_t document_id) const;
  [[nodiscard]] bool exact_duplicate_seen(std::string_view document) const noexcept;

 private:
  struct ExactKey {
    Hash128 full{};
    std::uint64_t quick{};
    friend bool operator==(const ExactKey&, const ExactKey&) = default;
  };
  struct ExactKeyHasher {
    std::size_t operator()(const ExactKey& key) const noexcept {
      return Hash128Hasher{}(key.full) ^ static_cast<std::size_t>(key.quick);
    }
  };

  DedupConfig config_;
  MinHasher minhasher_;
  BloomFilter bloom_;
  UnionFind union_find_;
  std::vector<DocumentRecord> records_;
  std::unordered_set<ExactKey, ExactKeyHasher> exact_seen_;
  std::unordered_map<ExactKey, std::size_t, ExactKeyHasher> exact_index_;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> lsh_buckets_;
  bool finished_ = false;

  void add_lsh_candidates(std::size_t document_id);
};

}  // namespace data_minhash_lsh_dedup
