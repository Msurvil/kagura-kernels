#include "data_minhash_lsh_dedup/deduplicator.hpp"

#include <algorithm>
#include <stdexcept>

namespace data_minhash_lsh_dedup {
namespace {

std::uint64_t band_key(const MinHashSignature& signature, std::size_t band,
                       std::size_t rows) noexcept {
  std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(band);
  const std::size_t begin = band * rows;
  for (std::size_t i = 0; i < rows; ++i) {
    state ^= static_cast<std::uint64_t>(signature.lanes[begin + i]) +
             0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    state *= 0xbf58476d1ce4e5b9ULL;
    state ^= state >> 29U;
  }
  return state;
}

}  // namespace

UnionFind::UnionFind(std::size_t count) : parent_(count), rank_(count, 0) {
  for (std::size_t i = 0; i < count; ++i) parent_[i] = i;
}

std::size_t UnionFind::add() {
  const std::size_t id = parent_.size();
  parent_.push_back(id);
  rank_.push_back(0);
  return id;
}

std::size_t UnionFind::find(std::size_t value) noexcept {
  std::size_t root = value;
  while (parent_[root] != root) root = parent_[root];
  while (parent_[value] != value) {
    const std::size_t next = parent_[value];
    parent_[value] = root;
    value = next;
  }
  return root;
}

void UnionFind::unite(std::size_t a, std::size_t b) noexcept {
  a = find(a);
  b = find(b);
  if (a == b) return;
  if (rank_[a] < rank_[b]) std::swap(a, b);
  parent_[b] = a;
  if (rank_[a] == rank_[b]) ++rank_[a];
}

Deduplicator::Deduplicator(DedupConfig config)
    : config_(config),
      minhasher_(config.shingle_size, config.seed),
      bloom_(config.expected_documents, config.bloom_false_positive_rate) {
  if (config_.bands == 0 || config_.rows_per_band == 0 ||
      config_.bands > kSignatureLanes / config_.rows_per_band ||
      config_.bands * config_.rows_per_band != kSignatureLanes) {
    throw std::invalid_argument("bands * rows_per_band must equal 128");
  }
  if (config_.jaccard_threshold < 0.0 || config_.jaccard_threshold > 1.0) {
    throw std::invalid_argument("Jaccard threshold must be in [0,1]");
  }
  records_.reserve(std::min<std::size_t>(config_.expected_documents, 1'000'000));
  exact_seen_.reserve(std::min<std::size_t>(config_.expected_documents, 1'000'000));
  exact_index_.reserve(std::min<std::size_t>(config_.expected_documents, 1'000'000));
  const std::size_t bucket_hint = config_.expected_documents > 4'000'000 / config_.bands
                                      ? 4'000'000
                                      : config_.expected_documents * config_.bands;
  lsh_buckets_.reserve(bucket_hint);
}

std::size_t Deduplicator::add(std::string_view document) {
  if (finished_) throw std::logic_error("cannot add after finish");
  const Hash128 full = hash128(document);
  const std::uint64_t quick = hash64(document);
  const ExactKey key{full, quick};
  const std::size_t id = union_find_.add();
  records_.push_back(DocumentRecord{quick, full, minhasher_.compute(document)});

  if (bloom_.possibly_contains(full)) {
    const auto found = exact_index_.find(key);
    if (found != exact_index_.end()) union_find_.unite(id, found->second);
  }
  bloom_.insert(full);
  exact_seen_.insert(key);
  exact_index_.try_emplace(key, id);
  add_lsh_candidates(id);
  return id;
}

std::vector<std::size_t> Deduplicator::add_chunk(std::span<const std::string_view> documents) {
  std::vector<std::size_t> ids;
  ids.reserve(documents.size());
  for (const std::string_view document : documents) ids.push_back(add(document));
  return ids;
}

void Deduplicator::add_lsh_candidates(std::size_t document_id) {
  const auto& signature = records_[document_id].signature;
  for (std::size_t band = 0; band < config_.bands; ++band) {
    const std::uint64_t key = band_key(signature, band, config_.rows_per_band);
    auto& bucket = lsh_buckets_[key];
    for (const std::size_t candidate : bucket) {
      if (MinHasher::similarity(signature, records_[candidate].signature) >=
          config_.jaccard_threshold) {
        union_find_.unite(document_id, candidate);
      }
    }
    bucket.push_back(document_id);
  }
}

void Deduplicator::finish() { finished_ = true; }

std::size_t Deduplicator::representative(std::size_t document_id) {
  if (document_id >= records_.size()) throw std::out_of_range("document id");
  return union_find_.find(document_id);
}

std::vector<std::size_t> Deduplicator::representatives() {
  std::vector<std::size_t> result(records_.size());
  for (std::size_t i = 0; i < result.size(); ++i) result[i] = representative(i);
  return result;
}

const DocumentRecord& Deduplicator::record(std::size_t document_id) const {
  if (document_id >= records_.size()) throw std::out_of_range("document id");
  return records_[document_id];
}

bool Deduplicator::exact_duplicate_seen(std::string_view document) const noexcept {
  const ExactKey key{hash128(document), hash64(document)};
  return exact_seen_.find(key) != exact_seen_.end();
}

}  // namespace data_minhash_lsh_dedup
