// SPDX-License-Identifier: MIT
#pragma once
#include <dspark/dspark.hpp>
#include <atomic>
#include <latch>
#include <thread>
#if !defined(_WIN32)
#include <pthread.h>
#include <sched.h>
#endif

namespace dspark::detail {

class Pin {
public:
    explicit Pin(unsigned cpu) noexcept;
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
    ~Pin();
    int error() const noexcept { return error_; }
    void check() const;
private:
#if defined(_WIN32)
    std::uintptr_t previous_ = 0;
#else
    cpu_set_t previous_{};
#endif
    int error_ = 0;
};

class Pool {
public:
    explicit Pool(PoolConfig config);
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    std::span<const unsigned> cpus() const noexcept { return cpus_; }

    template<class F>
    void parallel_for(std::size_t rows, const F& function) {
        if (threads_.empty()) {
            function(0, rows);
            return;
        }
        // No type-erasure allocation. dispatch joins the job before F expires.
        context_ = &function;
        run_ = [](const void* f, std::size_t begin, std::size_t end) {
            (*static_cast<const F*>(f))(begin, end);
        };
        dispatch(rows);
    }
private:
    void dispatch(std::size_t rows);
    void consume();
    void worker(unsigned cpu);
    void shutdown() noexcept;

    const std::vector<unsigned> cpus_;
    std::vector<std::thread> threads_;
    std::latch ready_;
    std::atomic<int> startup_error_{0};
    alignas(64) std::atomic<unsigned> epoch_{0};
    std::atomic<bool> stop_{false};
    const void* context_ = nullptr;
    void (*run_)(const void*, std::size_t, std::size_t) = nullptr;
    alignas(64) std::atomic<unsigned> remaining_{0};
    alignas(64) std::atomic<unsigned> pending_{0};
};
} // namespace dspark::detail
