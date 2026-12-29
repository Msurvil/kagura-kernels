#include "hsp/hotset_profile.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>

int main() {
  hsp::HotsetProfile p(2, 3, 4.0, 2);
  p.update(0, 1, 0.5);
  p.update(0, 1, 1.5);
  assert(p.total_tokens() == 2);
  const double after_decay = 2.0 * std::sqrt(0.5);
  assert(std::abs(p.frequency(0, 1) - after_decay) < 1e-12);
  assert(std::abs(p.gate_mass(0, 1) - after_decay) < 1e-12);
  assert(std::abs(p.frequency(0, 0)) < 1e-12);
  p.advance_tokens(2);
  assert(std::abs(p.frequency(0, 1) - 1.0) < 1e-12);
  assert(std::abs(p.gate_mass(0, 1) - 1.0) < 1e-12);
  bool threw = false;
  try { p.update(3, 0); } catch (const std::out_of_range&) { threw = true; }
  if (!threw) return 1;
  return 0;
}
