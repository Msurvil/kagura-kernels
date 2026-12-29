#include "hsp/hotset_profile.hpp"
#include <cassert>
#include <cstdint>
#include <vector>

int main() {
  hsp::HotsetProfile p(2, 5, 128.0, 16);
  for (std::size_t l = 0; l < 2; ++l)
    for (std::size_t e = 0; e < 5; ++e)
      for (int n = 0; n < static_cast<int>(l + e + 1); ++n) p.update(l, e, 0.25 * (e + 1));
  const auto bytes = hsp::encode(p);
  const auto q = hsp::decode(bytes);
  const auto bytes2 = hsp::encode(q);
  assert(bytes == bytes2);
  assert(q.num_layers() == 2 && q.num_experts() == 5);
  assert(q.total_tokens() == p.total_tokens());
  assert(q.compute_warm_plan(3) == p.compute_warm_plan(3));
  return 0;
}
