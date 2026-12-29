#pragma once

#include <kv/store.hpp>
#include <span>

namespace kv::detail {
using Sector = std::span<const std::byte, page_size>;

struct Fingerprint {
    std::uint64_t low; // XXH3-64
    std::uint64_t high;
    std::uint32_t crc;
    bool operator==(const Fingerprint&) const = default;
};
std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept;
Fingerprint fingerprint(Sector page) noexcept;

} // namespace kv::detail
