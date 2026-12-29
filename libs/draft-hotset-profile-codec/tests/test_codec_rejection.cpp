#include "hsp/hotset_profile.hpp"
#include <cassert>
#include <stdexcept>
#include <vector>

int main() {
  hsp::HotsetProfile p(1, 3, 10.0, 2);
  p.update(0, 1, 1.0);
  auto bytes = hsp::encode(p);
  for (std::size_t n : {std::size_t(0), std::size_t(10), bytes.size() - 1}) {
    bool threw = false;
    try { hsp::decode(std::span<const std::uint8_t>(bytes.data(), n)); }
    catch (const std::runtime_error&) { threw = true; }
    if (!threw) return 1;
  }
  auto corrupt = bytes;
  corrupt[corrupt.size() / 2] ^= 0x5a;
  bool threw = false;
  try { hsp::decode(corrupt); } catch (const std::runtime_error&) { threw = true; }
  if (!threw) return 1;
  return 0;
}
