#include "hsp/hotset_profile.hpp"
#include <cassert>
#include <cmath>

int main() {
  hsp::HotsetProfile stepwise(1, 2, 32.0, 4);
  hsp::HotsetProfile batched(1, 2, 32.0, 4);
  stepwise.update(0, 0, 0.75);
  stepwise.advance_tokens(7);
  stepwise.update(0, 1, 0.25);
  batched.update(0, 0, 0.75);
  batched.advance_tokens(7);
  batched.update(0, 1, 0.25);
  assert(stepwise.total_tokens() == batched.total_tokens());
  assert(stepwise.frequencies().size() == batched.frequencies().size());
  for (std::size_t i = 0; i < stepwise.frequencies().size(); ++i) {
    assert(std::abs(stepwise.frequencies()[i] - batched.frequencies()[i]) < 1e-15);
    assert(std::abs(stepwise.gate_masses()[i] - batched.gate_masses()[i]) < 1e-15);
  }
  const std::uint8_t text[] = {'1','2','3','4','5','6','7','8','9'};
  assert(hsp::crc32c(text) == 0xe3069283U);
  return 0;
}
