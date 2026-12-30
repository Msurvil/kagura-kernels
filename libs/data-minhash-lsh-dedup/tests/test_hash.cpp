#include "data_minhash_lsh_dedup/hash.hpp"

#include <cassert>
#include <string_view>

using namespace data_minhash_lsh_dedup;

int main() {
  constexpr std::string_view text = "deterministic hashing";
  const Hash128 a = hash128(text);
  const Hash128 b = hash128(text);
  assert(a == b);
  assert(hash64(text) == hash64(text));
  assert(a != hash128("deterministic hashing!"));
  assert(Hash128Hasher{}(a) == Hash128Hasher{}(b));
  return 0;
}
