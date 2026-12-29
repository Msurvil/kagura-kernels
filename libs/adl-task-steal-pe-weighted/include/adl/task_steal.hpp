// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

namespace adl {

enum class Core { performance, efficiency };
enum class Policy { weighted_steal, weighted_static, uniform_static };

struct Options {
    std::uint32_t max_experts = 256;
    double initial_ratio = 2.0; // P throughput divided by E throughput
    double alpha = 0.2;         // zero freezes calibration
};

struct Expert {
    std::uint32_t rows;
    std::uint32_t units_per_row = 1; // relative work for throughput measurement
};

struct Tile {
    std::uint32_t index;     // global block index in expert-major order
    std::uint32_t expert;
    std::uint32_t row_begin; // local to this expert
    std::uint32_t row_end;   // exclusive
};

struct WorkerStats {
    std::uint32_t begin = 0; // initial global block interval [begin, end)
    std::uint32_t end = 0;
    std::uint32_t executed = 0; // includes stolen blocks
    std::uint32_t stolen = 0;
    double work_units = 0;
    std::chrono::nanoseconds busy{};
};

// Single dispatcher. Worker 0 runs on the calling thread. All other threads
// persist across dispatches. Inspect stats and ratio only between dispatches.
class Scheduler {
public:
    explicit Scheduler(std::span<const Core> cores, Options options = {});
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] double ratio() const noexcept;
    [[nodiscard]] WorkerStats stats(std::size_t worker) const;

    // The callback is shared by reference and may run concurrently. All
    // invocations have finished when dispatch returns. Do not reenter.
    template<class F>
        requires std::is_nothrow_invocable_v<F&, std::size_t, Tile>
    void dispatch(std::span<const Expert> experts, std::uint32_t rows_per_tile,
                  F&& callback, Policy policy = Policy::weighted_steal) {
        auto invoke = [&callback](std::size_t worker, Tile tile) noexcept {
            std::invoke(callback, std::move(worker), std::move(tile));
        };
        run(experts, rows_per_tile, policy, &invoke,
            [](void* context, std::size_t worker, Tile tile) noexcept {
                (*static_cast<decltype(invoke)*>(context))(worker, tile);
            });
    }

private:
    using Function = void (*)(void*, std::size_t, Tile) noexcept;
    void run(std::span<const Expert>, std::uint32_t, Policy, void*, Function);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace adl
