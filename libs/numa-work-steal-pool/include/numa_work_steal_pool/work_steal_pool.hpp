// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace numa {

class WorkStealPool {
public:
    // Workers are background threads. The submitting thread participates too.
    explicit WorkStealPool(std::size_t workers = default_workers(),
                           std::size_t spin_iterations = 256,
                           std::size_t queue_capacity = 256);
    ~WorkStealPool();
    WorkStealPool(const WorkStealPool&) = delete;
    WorkStealPool& operator=(const WorkStealPool&) = delete;

    static std::size_t default_workers() noexcept;
    [[nodiscard]] std::size_t worker_count() const noexcept { return lanes_.size() - 1; }

    // A callback accepting (first, last) runs once per grain-sized tile.
    // Otherwise the callback receives a single index at a time.
    template<class Fn>
    void parallel_for(std::size_t begin, std::size_t end, std::size_t grain, Fn&& fn) {
        validate_grain(grain);
        if (begin >= end) {
            return;
        }
        Scope scope(*this);
        for_tree(begin, end, grain, fn, true);
    }

    // Map an index or a tile to T. Apply init once, to the left of the tree.
    template<class T, class Map, class Reduce>
    T parallel_reduce(std::size_t begin, std::size_t end, std::size_t grain,
                      T init, Map&& map_fn, Reduce&& reduce_fn) {
        validate_grain(grain);
        if (begin >= end) {
            return init;
        }
        Scope scope(*this);
        return std::invoke(reduce_fn, std::move(init),
                           reduce_tree<T>(begin, end, grain, map_fn, reduce_fn, true));
    }

private:
    struct Lane;
    struct Scope {
        explicit Scope(WorkStealPool& pool) noexcept;
        ~Scope();
        Lane* previous;
    };

    struct Task {
        void (*invoke)(void*);
        void* argument;
        std::exception_ptr error{};
        std::atomic<bool> done{false};
    };

    static thread_local Lane* current_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    std::vector<std::thread> workers_;
    const std::size_t spin_iterations_;
    std::atomic_flag caller_busy_{};
    std::atomic<bool> stopping_{false};
    // Low bit marks a possible waiter. The remaining bits count wakes.
    static constexpr std::uint32_t waiting = 1;
    alignas(64) std::atomic<std::uint32_t> epoch_{0};

    void shutdown() noexcept;
    void wake() noexcept;
    void worker_loop(Lane& lane) noexcept;
    [[nodiscard]] bool try_steal(Lane& lane) noexcept;
    [[nodiscard]] bool publish(Task& task, bool root) noexcept;
    void join(Task& task) noexcept;
    static void execute(Task& task) noexcept;

    static void validate_grain(std::size_t grain) {
        if (grain == 0) {
            throw std::invalid_argument("grain must be positive");
        }
    }

    static std::size_t midpoint(std::size_t first, std::size_t last,
                                std::size_t grain) noexcept {
        // Split on a tile boundary, avoiding overflow near SIZE_MAX.
        const auto tiles = 1 + (last - first - 1) / grain;
        return first + (tiles / 2) * grain;
    }

    template<class Left, class Right>
    void fork_join(Left left, Right right, bool root) {
        Task task{[](void* p) { (*static_cast<Right*>(p))(); }, &right};
        if (!publish(task, root)) {
            // No available lane or queue space. Keep the same grouping.
            left();
            right();
            return;
        }
        try {
            left();
        } catch (...) {
            join(task);
            throw;
        }
        join(task);
        if (task.error) {
            std::rethrow_exception(task.error);
        }
    }

    template<class Fn>
    void for_tree(std::size_t first, std::size_t last, std::size_t grain, Fn& fn, bool root) {
        if (last - first <= grain) {
            if constexpr (std::is_invocable_v<Fn&, std::size_t, std::size_t>) {
                std::invoke(fn, first, last);
            } else {
                for (auto i = first; i < last; ++i) {
                    std::invoke(fn, i);
                }
            }
            return;
        }
        const auto mid = midpoint(first, last, grain);
        fork_join([&] { for_tree(first, mid, grain, fn, false); },
                  [&] { for_tree(mid, last, grain, fn, false); }, root);
    }

    template<class T, class Map, class Reduce>
    T reduce_tree(std::size_t first, std::size_t last, std::size_t grain,
                  Map& map, Reduce& reduce, bool root) {
        if (last - first <= grain) {
            if constexpr (std::is_invocable_v<Map&, std::size_t, std::size_t>) {
                return std::invoke(map, first, last);
            } else {
                T result = std::invoke(map, first);
                for (auto i = first + 1; i < last; ++i) {
                    result = std::invoke(reduce, std::move(result), std::invoke(map, i));
                }
                return result;
            }
        }
        const auto mid = midpoint(first, last, grain);
        std::optional<T> left, right;
        fork_join([&] { left.emplace(reduce_tree<T>(first, mid, grain, map, reduce, false)); },
                  [&] { right.emplace(reduce_tree<T>(mid, last, grain, map, reduce, false)); },
                  root);
        return std::invoke(reduce, std::move(*left), std::move(*right));
    }
};

} // namespace numa
