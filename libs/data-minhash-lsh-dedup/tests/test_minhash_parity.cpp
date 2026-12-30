#include "data_minhash_lsh_dedup/minhash.hpp"

#include <cassert>
#include <string_view>

using namespace data_minhash_lsh_dedup;

int main() {
  MinHasher hasher(5, 1234567);
  for (const std::string_view text : {"", "abcd", "the quick brown fox jumps over the lazy dog",
                                      "int main() { return 42; }\n"}) {
    assert(hasher.compute_scalar(text) == hasher.compute_avx2(text));
    assert(hasher.compute(text) == hasher.compute_avx2(text));
  }
  return 0;
}
