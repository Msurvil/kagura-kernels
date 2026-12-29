#pragma once

#include "bench_stat/stats.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace bench_stat {

namespace detail {
// An indirect call through a volatile function pointer makes the object's
// storage observable on compilers without GNU-style inline assembly.
inline void consume(const volatile void*) noexcept {}
inline void (*volatile consume_ptr)(const volatile void*) noexcept = consume;
} // namespace detail

template<class T>
inline void do_not_optimize(const T& value) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(BENCH_STAT_PORTABLE_BARRIER)
    if constexpr (std::is_scalar_v<T> && sizeof(T) <= sizeof(void*)) {
        __asm__ __volatile__("" : : "g"(value) : "memory");
    } else {
        __asm__ __volatile__("" : : "m"(value) : "memory");
    }
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
    detail::consume_ptr(std::addressof(value));
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct Benchmark {
    std::string name;
    std::size_t iterations_per_sample;
    Samples samples_ns; // one elapsed nanoseconds / iterations value per timed batch
    bool operator==(const Benchmark&) const = default;
};

struct RunnerOptions {
    std::chrono::nanoseconds warmup = std::chrono::milliseconds(5);
    std::chrono::nanoseconds target_sample = std::chrono::milliseconds(1);
    std::chrono::nanoseconds target_time = std::chrono::milliseconds(100);
    std::size_t min_samples = 20;
    std::size_t max_samples = 500;
    std::size_t max_iterations = 100'000'000;
};

class BenchRunner {
public:
    explicit BenchRunner(RunnerOptions options = {});

    // The callable is borrowed for the duration of run(), including warmup.
    template<class Function>
    Benchmark run(std::string name, Function&& function) const {
        return measure(std::move(name), [&](std::size_t iterations) {
            for (std::size_t i = 0; i < iterations; ++i) {
                if constexpr (std::is_void_v<std::invoke_result_t<Function&>>) {
                    std::invoke(function);
                    std::atomic_signal_fence(std::memory_order_seq_cst);
                } else {
                    do_not_optimize(std::invoke(function));
                }
            }
        });
    }

private:
    Benchmark measure(std::string name, const std::function<void(std::size_t)>& batch) const;
    RunnerOptions options_;
};

} // namespace bench_stat
