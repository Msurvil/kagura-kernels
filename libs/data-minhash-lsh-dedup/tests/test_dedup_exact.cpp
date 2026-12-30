#include "data_minhash_lsh_dedup/deduplicator.hpp"

#include <array>
#include <cassert>

using namespace data_minhash_lsh_dedup;

int main() {
  DedupConfig config;
  config.expected_documents = 16;
  config.jaccard_threshold = 1.0;
  Deduplicator dedup(config);
  const auto first = dedup.add("same document");
  const auto second = dedup.add("same document");
  assert(first == 0 && second == 1);
  assert(dedup.exact_duplicate_seen("same document"));
  assert(dedup.representative(second) == dedup.representative(first));
  assert(dedup.document_count() == 2);
  const std::array<std::string_view, 2> chunk{"chunk one", "chunk two"};
  const auto ids = dedup.add_chunk(chunk);
  assert(ids.size() == 2 && ids[0] == 2 && ids[1] == 3);
  dedup.finish();
  return 0;
}
