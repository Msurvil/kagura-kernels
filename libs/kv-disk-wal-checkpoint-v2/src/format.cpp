#include "kvwal/format.hpp"
#include "kvwal/hash.hpp"
#include "binary.hpp"

namespace kvwal {

FrameBytes encode(Frame frame) noexcept {
    FrameBytes bytes{};
    auto* p = bytes.data();
    std::memcpy(p, "WAL2", 4);
    detail::put(p + 4, static_cast<std::uint32_t>(frame.op));
    detail::put(p + 8, frame.lsn);
    detail::put(p + 16, frame.value);
    detail::put(p + 24, frame.index);
    detail::put(p + 28, crc32c(std::span{bytes}.first<28>()));
    return bytes;
}

bool decode(std::span<const std::byte, frame_size> bytes, Frame& frame) noexcept {
    const auto* p = bytes.data();
    const auto kind = detail::load<std::uint32_t>(p + 4);
    const auto lsn = detail::load<std::uint64_t>(p + 8);
    if (std::memcmp(p, "WAL2", 4) || kind < 1 || kind > 4 || lsn == 0 ||
        detail::load<std::uint32_t>(p + 28) != crc32c(bytes.first<28>())) return false;
    frame = {static_cast<Op>(kind), lsn, detail::load<std::uint64_t>(p + 16),
             detail::load<std::uint32_t>(p + 24)};
    return true;
}

} // namespace kvwal
