// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace hybrid {

enum class CoreKind { performance, efficiency, uniform };

// One allowed logical processor per physical core. Windows CPU numbers are group-relative.
struct Core {
    std::uint16_t group;
    std::uint32_t cpu;
    CoreKind kind;
    double throughput; // Synthetic units or measured iterations/us after pool startup.
};

class TopologyConfig {
public:
    static TopologyConfig detect(std::size_t reserve_e_cores = 0);
    static TopologyConfig synthetic(std::size_t p_cores, std::size_t e_cores,
                                    std::size_t reserve_e_cores = 0,
                                    double p_rate = 1.8, double e_rate = 1.0);

    [[nodiscard]] std::span<const Core> workers() const noexcept { return workers_; }
    [[nodiscard]] std::span<const Core> reserved() const noexcept { return reserved_; }
    [[nodiscard]] bool is_synthetic() const noexcept { return synthetic_; }

private:
    friend class ThreadPool;
    TopologyConfig(std::vector<Core> cores, std::size_t reserve, bool synthetic);
    std::vector<Core> workers_;
    std::vector<Core> reserved_;
    bool synthetic_;
};

struct IdleOptions {
    std::chrono::microseconds spin{100};
    bool allow_waitpkg = true;
};

enum class IdleState { running, spinning, parked };

struct WorkerStats {
    std::size_t initial_begin;
    std::size_t initial_end;
    std::size_t executed;
    std::size_t stolen; // Subset of executed, taken from another worker's range.
    std::uint64_t spin_windows;
    std::uint64_t parks;
    IdleState state;
    bool pinned;
};

class ThreadPool {
public:
    explicit ThreadPool(TopologyConfig topology = TopologyConfig::detect(),
                        IdleOptions idle = {});
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void begin_round();
    void end_round();

    // Synchronous. The same callable is shared by all workers for the duration
    // of this call. It must be thread-safe and must not re-enter this pool.
    template<class F>
    void parallel_for_weighted(std::size_t count, F&& fn, std::size_t grain = 1) {
        dispatch(count, grain, fn, true);
    }

    // Equal contiguous ranges without stealing, also used by the benchmark.
    template<class F>
    void parallel_for_static(std::size_t count, F&& fn) {
        dispatch(count, 1, fn, false);
    }

    [[nodiscard]] const TopologyConfig& topology() const noexcept;
    [[nodiscard]] bool uses_waitpkg() const noexcept;
    [[nodiscard]] WorkerStats stats(std::size_t worker) const;

private:
    using Invoke = void (*)(void*, std::size_t, std::size_t);

    template<class F>
    void dispatch(std::size_t count, std::size_t grain, F& fn, bool weighted) {
        auto call = [&fn](std::size_t index, std::size_t worker) {
            if constexpr (std::is_invocable_v<F&, std::size_t, std::size_t>) {
                std::invoke(fn, index, worker);
            } else {
                std::invoke(fn, index);
            }
        };
        submit(count, grain, weighted, &call, [](void* ctx, std::size_t i, std::size_t w) {
            (*static_cast<decltype(call)*>(ctx))(i, w);
        });
    }

    void submit(std::size_t count, std::size_t grain, bool weighted, void* ctx, Invoke invoke);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hybrid
