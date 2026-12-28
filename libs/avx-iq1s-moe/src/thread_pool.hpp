// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

namespace iq1s_moe {

using ParallelTask = void (*)(void *, std::size_t) noexcept;

class ThreadPool {
public:
    explicit ThreadPool(std::size_t requested_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool & operator=(const ThreadPool &) = delete;
    [[nodiscard]] std::size_t thread_count() const noexcept { return total_threads_; }
    void run(std::size_t task_count, ParallelTask task, void *context) noexcept;

private:
    void stop_and_join() noexcept;
    void worker_loop() noexcept;

    std::size_t total_threads_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable finished_;
    bool stopping_ = false;
    std::size_t generation_ = 0;
    std::size_t remaining_workers_ = 0;
    std::size_t task_count_ = 0;
    ParallelTask task_ = nullptr;
    void *context_ = nullptr;
    alignas(64) std::atomic<std::size_t> next_task_{0};
};

} // namespace iq1s_moe
