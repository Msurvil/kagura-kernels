// SPDX-License-Identifier: MIT
#pragma once

#include <nvme/reader.hpp>

namespace nvme::detail {

inline constexpr std::size_t wake_slot = static_cast<std::size_t>(-1);
struct Completion {
    std::size_t slot = wake_slot;
    std::uint32_t bytes = 0;
    std::uint32_t error = 0;
};

// Only wake() is called from outside the lane poller. Each successful read
// owns one slot until wait() returns its completion, even after cancellation.
struct Queue {
    virtual ~Queue() = default;
    virtual void wake() noexcept = 0;
    virtual std::uint32_t read(std::size_t slot, std::byte* data, std::uint32_t bytes,
                               std::uint64_t offset) noexcept = 0;
    virtual void cancel(std::size_t slot) noexcept = 0;
    virtual Completion wait() noexcept = 0;
};

struct Queues {
    Backend backend;
    std::unique_ptr<Queue> demand;
    std::unique_ptr<Queue> prefetch;
};

Queues open_queues(const char* path, std::span<std::byte> demand,
                   std::span<std::byte> prefetch, const Options& options);

} // namespace nvme::detail
