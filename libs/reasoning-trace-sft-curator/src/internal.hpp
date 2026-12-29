// SPDX-License-Identifier: MIT
#pragma once
#include "trace_curator/curator.hpp"

namespace trace_curator::detail {

inline std::uint64_t mix(std::uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Scratch {
    std::vector<std::uint64_t> seen;
};
Analysis analyze(const Session&, const Config&, Scratch&);
void quote(std::string& out, std::string_view text, bool escape_bytes = false);

} // namespace trace_curator::detail
