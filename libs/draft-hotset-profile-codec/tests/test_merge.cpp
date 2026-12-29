#include "hsp/hotset_profile.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>

int main() {
  hsp::HotsetProfile a(1, 2, 50.0, 5);
  hsp::HotsetProfile b(1, 2, 50.0, 5);
  a.update(0, 0, 2.0);
  b.update(0, 1, 4.0);
  a.merge(b, 0.25);
  assert(std::abs(a.frequency(0, 0) - 1.0) < 1e-12);
  assert(std::abs(a.frequency(0, 1) - 0.25) < 1e-12);
  assert(std::abs(a.gate_mass(0, 1) - 1.0) < 1e-12);
  bool threw = false;
  try {
    hsp::HotsetProfile c(1, 2, 51.0, 5);
    a.merge(c);
  } catch (const std::invalid_argument&) { threw = true; }
  if (!threw) return 1;
  return 0;
}
