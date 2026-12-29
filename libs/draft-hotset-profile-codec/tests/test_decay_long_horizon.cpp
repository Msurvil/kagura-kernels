#include "hsp/hotset_profile.hpp"
#include <cassert>
#include <cmath>
#include <limits>

int main() {
  hsp::HotsetProfile p(1, 1, 1000.0, 10);
  p.update(0, 0, 1.0);
  p.advance_tokens(std::numeric_limits<std::uint64_t>::max());
  assert(p.total_tokens() == std::numeric_limits<std::uint64_t>::max());
  assert(std::isfinite(p.frequency(0, 0)));
  assert(std::isfinite(p.gate_mass(0, 0)));
  assert(p.frequency(0, 0) >= 0.0);
  return 0;
}
