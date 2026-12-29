#pragma once

#include <nvme/priority.hpp>

#include <array>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

namespace nvme {

// Single-owner ready queues. FIFO within each priority, with one background
// turn after MaxForegroundBurst foreground dispatches when both are ready.
template<class T, std::size_t Capacity, std::size_t MaxForegroundBurst = 8>
class SimulatedPriorityScheduler {
    static_assert(Capacity > 0 && MaxForegroundBurst > 0);
    static_assert(std::is_nothrow_move_constructible_v<T>);

    struct Queue {
        std::array<std::optional<T>, Capacity> slots{};
        std::size_t head = 0;
        std::size_t size = 0;

        std::optional<T> pop() noexcept {
            auto result = std::move(slots[head]);
            slots[head].reset();
            head = (head + 1) % Capacity;
            --size;
            return result;
        }
    };

public:
    // Capacity is per priority. A full queue leaves the argument untouched.
    [[nodiscard]] bool try_push(Priority priority, T&& item) noexcept {
        auto& queue = priority == Priority::background ? background_ : foreground_;
        if (queue.size == Capacity) {
            return false;
        }
        queue.slots[(queue.head + queue.size) % Capacity].emplace(std::move(item));
        ++queue.size;
        return true;
    }

    [[nodiscard]] std::optional<T> pop(bool background_ready = true) noexcept {
        const bool can_dispatch_bg = background_ready && background_.size != 0;
        if (foreground_.size != 0 && (!can_dispatch_bg || burst_ < MaxForegroundBurst)) {
            if (background_.size == 0) {
                burst_ = 0;
            } else if (burst_ < MaxForegroundBurst) {
                ++burst_;
            }
            return foreground_.pop();
        }
        if (can_dispatch_bg) {
            burst_ = 0;
            return background_.pop();
        }
        return std::nullopt;
    }

    [[nodiscard]] std::size_t size(Priority priority) const noexcept {
        return priority == Priority::background ? background_.size : foreground_.size;
    }

private:
    Queue foreground_;
    Queue background_;
    std::size_t burst_ = 0;
};

} // namespace nvme
