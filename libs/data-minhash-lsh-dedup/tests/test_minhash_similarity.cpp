#include "data_minhash_lsh_dedup/minhash.hpp"

#include <cassert>

using namespace data_minhash_lsh_dedup;

int main() {
  MinHasher hasher;
  const auto a = hasher.compute("alpha beta gamma delta epsilon zeta eta theta");
  const auto b = hasher.compute("alpha beta gamma delta epsilon zeta eta theta");
  const auto c = hasher.compute("completely unrelated words and symbols 12345");
  assert(MinHasher::similarity(a, b) == 1.0);
  assert(MinHasher::similarity(a, c) < 0.75);
  return 0;
}
