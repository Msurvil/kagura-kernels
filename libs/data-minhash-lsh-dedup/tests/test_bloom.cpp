#include "data_minhash_lsh_dedup/bloom_filter.hpp"

#include <cassert>
#include <string>

using namespace data_minhash_lsh_dedup;

int main() {
  BloomFilter filter(10000, 1e-4);
  for (int i = 0; i < 10000; ++i) filter.insert(hash128(std::to_string(i)));
  for (int i = 0; i < 10000; ++i) assert(filter.possibly_contains(hash128(std::to_string(i))));
  std::size_t false_positives = 0;
  for (int i = 10000; i < 30000; ++i) false_positives += filter.possibly_contains(hash128(std::to_string(i)));
  assert(false_positives < 100);
  assert(filter.theoretical_false_positive_rate() <= 1e-4);
  assert(filter.block_count() > 0);
  return 0;
}
