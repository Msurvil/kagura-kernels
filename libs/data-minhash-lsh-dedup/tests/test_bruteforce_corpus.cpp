#include "data_minhash_lsh_dedup/deduplicator.hpp"

#include <cassert>
#include <string>
#include <unordered_set>

using namespace data_minhash_lsh_dedup;

namespace test_helpers {
std::unordered_set<std::string> shingles(const std::string& text, std::size_t k) {
  std::unordered_set<std::string> result;
  for (std::size_t i = 0; i + k <= text.size(); ++i) result.insert(text.substr(i, k));
  return result;
}
double brute_jaccard(const std::string& a, const std::string& b, std::size_t k) {
  const auto left = shingles(a, k);
  const auto right = shingles(b, k);
  std::size_t intersection = 0;
  for (const auto& item : left) intersection += right.contains(item);
  const std::size_t union_size = left.size() + right.size() - intersection;
  return union_size == 0 ? 1.0 : static_cast<double>(intersection) / union_size;
}
}  // namespace test_helpers

int main() {
  std::string base;
  for (int i = 0; i < 40; ++i) {
    base += "for (int index = 0; index < 128; ++index) total += values[index]; // block " +
            std::to_string(i) + "\n";
  }
  std::string mutated = base;
  const std::size_t mutation = mutated.find("block 0");
  mutated[mutation + 6] = '9';
  const std::string unrelated = "network packet parser with a different vocabulary and control flow\n";
  assert(test_helpers::brute_jaccard(base, mutated, 5) > 0.9);
  assert(test_helpers::brute_jaccard(base, unrelated, 5) < 0.2);

  DedupConfig config;
  config.expected_documents = 8;
  config.jaccard_threshold = 0.85;
  Deduplicator dedup(config);
  const std::size_t first = dedup.add(base);
  const std::size_t second = dedup.add(mutated);
  const std::size_t third = dedup.add(unrelated);
  assert(dedup.representative(first) == dedup.representative(second));
  assert(dedup.representative(first) != dedup.representative(third));
  return 0;
}
