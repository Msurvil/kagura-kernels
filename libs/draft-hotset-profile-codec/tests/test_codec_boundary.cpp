#include "hsp/hotset_profile.hpp"
#include <cassert>
#include <cstdint>
#include <stdexcept>

int main() {
  bool threw = false;
  try { hsp::HotsetProfile bad(0, 2, 10.0, 1); } catch (const std::invalid_argument&) { threw = true; }
  if (!threw) return 1;
  threw = false;
  try { hsp::HotsetProfile bad(1, 2, 10.0, 0); } catch (const std::invalid_argument&) { threw = true; }
  if (!threw) return 1;
  hsp::HotsetProfile p(1, 2, 10.0, 1);
  auto bytes = hsp::encode(p);
  bytes[0] = 'X';
  threw = false;
  try { hsp::decode(bytes); } catch (const std::runtime_error&) { threw = true; }
  if (!threw) return 1;
  return 0;
}
