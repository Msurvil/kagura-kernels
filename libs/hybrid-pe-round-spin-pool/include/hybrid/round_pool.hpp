// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace hybrid {

// Optional caller-side pinning. Changes only the calling thread's affinity.
[[nodiscard]] bool pin_current_thread(int cpu) noexcept;

enum class CoreKind { performance, efficiency };

struct WorkerConfig {
    CoreKind core = CoreKind::performance;
    int cpu = -1;  // Logical CPU, or -1 to inherit affinity.
};

struct PoolOptions {
    // Leave empty for uniform, unpinned workers, or supply one entry per worker.
    std::vector<WorkerConfig> workers;
    CoreKind caller_core = CoreKind::performance;
    std::uint32_t p_weight = 2;
    std::uint32_t e_weight = 1;
    std::chrono::microseconds watchdog{50'000};
    bool enable_waitpkg = false;
};

// A single coordinator owns the round and dispatch APIs. Callbacks run concurrently
// and must not re-enter these APIs on the same pool.
class RoundPool {
public:
    // The calling thread is an additional participant with ID worker_count.
    explicit RoundPool(std::size_t worker_count, const PoolOptions& options = {});
    ~RoundPool();

    RoundPool(const RoundPool&) = delete;
    RoundPool& operator=(const RoundPool&) = delete;

    void begin_round() noexcept;
    void end_round() noexcept;

    // Invoke fn(index) or fn(index, participant_id) once per index in [0, count).
    template<class Fn>
    void dispatch_sync(std::size_t count, Fn&& fn) {
        auto slice = [&](std::size_t first, std::size_t last, std::size_t id) {
            for (auto i = first; i < last; ++i) {
                if constexpr (std::is_invocable_v<Fn&, std::size_t>) {
                    std::invoke(fn, i);
                } else {
                    std::invoke(fn, i, id);
                }
            }
        };
        submit(count, &slice, [](void* context, std::size_t first, std::size_t last,
                                 std::size_t id) {
            (*static_cast<decltype(slice)*>(context))(first, last, id);
        });
    }

    // Invoke fn(first, last) on half-open tiles, or fn(i) on each element.
    template<class Fn>
    void parallel_for(std::size_t begin, std::size_t end, std::size_t grain, Fn&& fn) {
        if (grain == 0) {
            throw std::invalid_argument("grain must be positive");
        }
        if (begin >= end) {
            return;
        }
        const auto tiles = 1 + (end - begin - 1) / grain;
        dispatch_sync(tiles, [&](std::size_t tile) {
            const auto first = begin + tile * grain;
            const auto last = end - first < grain ? end : first + grain;
            if constexpr (std::is_invocable_v<Fn&, std::size_t, std::size_t>) {
                std::invoke(fn, first, last);
            } else {
                for (auto i = first; i < last; ++i) {
                    std::invoke(fn, i);
                }
            }
        });
    }

    [[nodiscard]] std::size_t worker_count() const noexcept;
    [[nodiscard]] std::size_t parked_workers() const noexcept;
    [[nodiscard]] bool worker_pinned(std::size_t id) const noexcept;
    [[nodiscard]] bool using_waitpkg() const noexcept;

private:
    using Slice = void (*)(void*, std::size_t, std::size_t, std::size_t);
    void submit(std::size_t count, void* context, Slice invoke);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class [[nodiscard]] ScopedRoundGuard {
public:
    explicit ScopedRoundGuard(RoundPool& pool) noexcept : pool_(pool) { pool_.begin_round(); }
    ~ScopedRoundGuard() { pool_.end_round(); }
    ScopedRoundGuard(const ScopedRoundGuard&) = delete;
    ScopedRoundGuard& operator=(const ScopedRoundGuard&) = delete;

private:
    RoundPool& pool_;
};

}  // namespace hybrid
