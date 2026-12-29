#pragma once

#include "draft_promo/stream_event_backend.hpp"

#include <cstddef>
#include <vector>

namespace draft_promo {

// Time advances only on advance_to or wait. Transfer wins ties between streams.
class SimBackend final : public StreamEventBackend {
public:
    explicit SimBackend(std::size_t capacity_per_stream = 256);
    SimBackend(const SimBackend&) = delete;
    SimBackend& operator=(const SimBackend&) = delete;

    [[nodiscard]] Fence try_submit(Stream stream, Job job) noexcept override;
    [[nodiscard]] std::uint64_t completed(Stream stream) const noexcept override;
    bool wait(Fence fence) noexcept override;
    bool advance_to(std::uint64_t tick) noexcept;
    [[nodiscard]] std::uint64_t now() const noexcept { return now_; }

private:
    struct Event {
        Job job;
        std::uint64_t due;
    };
    struct Lane {
        std::vector<Event> queue;
        std::uint64_t issued{};
        std::uint64_t done{};
        std::uint64_t available{};
        [[nodiscard]] const Event* next() const noexcept;
    };

    Lane transfer_;
    Lane compute_;
    std::uint64_t now_{};
};

} // namespace draft_promo
