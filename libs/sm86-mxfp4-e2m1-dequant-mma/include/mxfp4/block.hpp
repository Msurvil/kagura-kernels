#pragma once

#include <cstddef>
#include <cstdint>

namespace mxfp4 {

inline constexpr std::size_t kBlockValues = 32;
inline constexpr std::size_t kBlockBytes = 17;

// OCP MXFP4 stores one E8M0 scale followed by 16 packed bytes of E2M1.
// Byte i contains element 2*i in its low nibble and element 2*i+1 in its high nibble.
struct BlockMXFP4 {
  std::uint8_t scale;
  std::uint8_t data[16];
};
static_assert(sizeof(BlockMXFP4) == kBlockBytes, "MXFP4 blocks must be packed to 17 bytes");
static_assert(alignof(BlockMXFP4) == 1, "MXFP4 blocks must have byte alignment");

} // namespace mxfp4

