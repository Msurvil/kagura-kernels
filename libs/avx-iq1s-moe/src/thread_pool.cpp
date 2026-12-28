// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "thread_pool.hpp"

#include <algorithm>

namespace iq1s_moe {

ThreadPool::ThreadPool(std::size_t requested_threads)
    : total_threads_(std::clamp<std::size_t>(requested_threads == 0U ?
                                                 static_cast<std::size_t>(std::thread::hardware_concurrency()) :
                                                 requested_threads,
                                             1U, 32U)) {
    workers_.reserve(total_threads_ > 1U ? total_threads_ - 1U : 0U);
    try {
        for (std::size_t index = 1U; index < total_threads_; ++index) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    } catch (...) {
        // The destructor won't run if construction fails partway through.
        stop_and_join();
        throw;
    }
}

ThreadPool::~ThreadPool() {
    stop_and_join();
}

void ThreadPool::stop_and_join() noexcept {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        ++generation_;
    }
    wake_.notify_all();
    for (std::thread &worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void ThreadPool::run(std::size_t task_count, ParallelTask task, void *context) noexcept {
    if (task_count == 0U || task == nullptr) {
        return;
    }
    {
        std::lock_guard lock(mutex_);
        task_count_ = task_count;
        task_ = task;
        context_ = context;
        next_task_.store(0U, std::memory_order_relaxed);
        remaining_workers_ = workers_.size();
        ++generation_;
    }
    wake_.notify_all();
    for (;;) {
        const std::size_t index = next_task_.fetch_add(1U, std::memory_order_relaxed);
        if (index >= task_count) {
            break;
        }
        task(context, index);
    }
    std::unique_lock lock(mutex_);
    finished_.wait(lock, [this] { return remaining_workers_ == 0U; });
}

void ThreadPool::worker_loop() noexcept {
    std::size_t observed_generation = 0U;
    for (;;) {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [this, observed_generation] {
            return stopping_ || generation_ != observed_generation;
        });
        if (stopping_) {
            return;
        }
        observed_generation = generation_;
        const std::size_t task_count = task_count_;
        ParallelTask task = task_;
        void *context = context_;
        lock.unlock();
        for (;;) {
            const std::size_t index = next_task_.fetch_add(1U, std::memory_order_relaxed);
            if (index >= task_count) {
                break;
            }
            task(context, index);
        }
        lock.lock();
        if (remaining_workers_ > 0U) {
            --remaining_workers_;
        }
        if (remaining_workers_ == 0U) {
            finished_.notify_one();
        }
    }
}

} // namespace iq1s_moe
