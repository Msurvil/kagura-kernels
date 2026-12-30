#include "data_minhash_lsh_dedup/deduplicator.hpp"

#include <cassert>
#include <stdexcept>

using namespace data_minhash_lsh_dedup;

int main() {
  MinHasher one(1);
  assert(one.compute("").lanes[0] == 0xffffffffU);
  assert(one.compute("x").lanes[0] != 0xffffffffU);
  bool threw = false;
  try {
    MinHasher invalid(0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);
  threw = false;
  try {
    DedupConfig bad;
    bad.bands = 16;
    bad.rows_per_band = 4;
    Deduplicator invalid(bad);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);
  threw = false;
  try {
    DedupConfig bad;
    bad.jaccard_threshold = 1.1;
    Deduplicator invalid(bad);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);
  return 0;
}
