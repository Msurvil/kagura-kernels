#include "data_minhash_lsh_dedup/deduplicator.hpp"

#include <cassert>

using namespace data_minhash_lsh_dedup;

int main() {
  DedupConfig config;
  config.expected_documents = 32;
  config.jaccard_threshold = 0.70;
  Deduplicator dedup(config);
  const auto a = dedup.add("for (int i = 0; i < 100; ++i) total += values[i]; return total;");
  const auto b = dedup.add("for (int i = 0; i < 100; ++i) total += values[i]; return total; // note");
  const auto c = dedup.add("a completely different document with unrelated content");
  assert(dedup.representative(a) == dedup.representative(b));
  assert(dedup.representative(c) != dedup.representative(a));
  dedup.finish();
  return 0;
}
