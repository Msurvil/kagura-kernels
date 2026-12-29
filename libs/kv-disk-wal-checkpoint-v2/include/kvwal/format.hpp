#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace kvwal {

inline constexpr std::uint32_t alignment = 4096;
inline constexpr std::size_t frame_size = 32;
using FrameBytes = std::array<std::byte, frame_size>;

enum class Op : std::uint32_t {
    AllocPage = 1, LinkPrefix = 2, CommitCheckpoint = 3, EvictPage = 4
};

struct Frame {
    Op op;
    std::uint64_t lsn;
    std::uint64_t value; // Page fingerprint or session ID.
    std::uint32_t index; // Physical slot or committed link count.
    bool operator==(const Frame&) const = default;
};

FrameBytes encode(Frame frame) noexcept;
bool decode(std::span<const std::byte, frame_size> bytes, Frame& frame) noexcept;

} // namespace kvwal
