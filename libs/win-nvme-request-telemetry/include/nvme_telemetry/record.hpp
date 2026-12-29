#pragma once

#include <cstdint>
#include <type_traits>

namespace nvme_telemetry {

enum class Stage : std::uint8_t {
    enqueue, submit, first_subblock_done, last_subblock_done, h2d_ready
};

struct alignas(64) IoRequestRecord {
    std::uint64_t request_id{};
    std::uint64_t enqueue_ns{};
    std::uint64_t submit_ns{};
    std::uint64_t first_subblock_done_ns{};
    std::uint64_t last_subblock_done_ns{};
    std::uint64_t h2d_ready_ns{};
    std::uint32_t bytes{};
    std::uint32_t subblocks{};
    std::uint16_t lane{};
    std::uint16_t layer{};
    std::uint32_t flags{};

    // Low bits record the stages present, including timestamps equal to zero.
    static constexpr std::uint32_t complete_mask = 0x1f;
    static constexpr std::uint32_t failed = 1u << 5;
    static constexpr std::uint32_t cancelled = 1u << 6;

    [[nodiscard]] constexpr bool stamp_at(Stage stage, std::uint64_t ns) noexcept {
        const auto index = static_cast<unsigned>(stage);
        if (index > static_cast<unsigned>(Stage::h2d_ready)) {
            return false;
        }
        const auto bit = 1u << index;
        if ((flags & (complete_mask | failed | cancelled)) != bit - 1) {
            return false;
        }
        switch (stage) {
        case Stage::enqueue:
            if (subblocks == 0) return false;
            enqueue_ns = ns;
            break;
        case Stage::submit:
            if (ns < enqueue_ns) return false;
            submit_ns = ns;
            break;
        case Stage::first_subblock_done:
            if (ns < submit_ns) return false;
            first_subblock_done_ns = ns;
            break;
        case Stage::last_subblock_done:
            if (ns < first_subblock_done_ns) return false;
            last_subblock_done_ns = ns;
            break;
        case Stage::h2d_ready:
            if (ns < last_subblock_done_ns) return false;
            h2d_ready_ns = ns;
            break;
        }
        flags |= bit;
        return true;
    }

    template<class Clock>
    [[nodiscard]] constexpr bool stamp(Stage stage, Clock& clock) noexcept(noexcept(clock.now_ns())) {
        return stamp_at(stage, clock.now_ns());
    }

    [[nodiscard]] constexpr bool succeeded() const noexcept {
        return (flags & (complete_mask | failed | cancelled)) == complete_mask &&
               subblocks != 0 && enqueue_ns <= submit_ns &&
               submit_ns <= first_subblock_done_ns &&
               first_subblock_done_ns <= last_subblock_done_ns &&
               last_subblock_done_ns <= h2d_ready_ns;
    }

    constexpr bool operator==(const IoRequestRecord&) const noexcept = default;
};

static_assert(sizeof(IoRequestRecord) == 64 && alignof(IoRequestRecord) == 64);
static_assert(std::is_trivially_copyable_v<IoRequestRecord>);

} // namespace nvme_telemetry
