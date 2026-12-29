// SPDX-License-Identifier: MIT
#pragma once

#include "../support/data.hpp"

#include <bit>
#include <stdexcept>
#include <string>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed: " #expr); } while (false)

namespace tests {
using zhl::Bytes;
using zhl::HuffmanCodec;
using zhl::TansCodec;

inline const Bytes sample{255, 0, 255, 17, 255, 17, 255, 255, 17, 255, 255, 255, 0, 255, 255, 255};
// v1 streams with symbols 0, 17, 255. Lengths are 2, 2, 1 and counts are 2, 3, 11.
inline const Bytes huffman_v1{
    0x48, 0x13, 16, 0, 0, 0, 2, 0, 17, 255, 0x10, 0xb3, 0x29, 0x44, 0x02, 0x74, 0x3c, 0xc8, 0x49};
inline const Bytes tans_v1{
    0x54, 0x14, 16, 0, 0, 0, 2, 0, 17, 255, 0xb6, 0x68, 0xaf, 0x91, 0x29, 0xe5, 0x65, 0x17};

// Locate the marker independently of the library's buffered bit reader.
inline std::size_t marker(const Bytes& frame) {
    const auto last = frame.size() - 5;
    CHECK(frame[last] != 0);
    return last * 8 + static_cast<unsigned>(std::bit_width(frame[last])) - 1u;
}

void malformed();
void fuzz();
} // namespace tests
