// SPDX-License-Identifier: MIT
#include "numa_work_steal_pool/work_steal_pool.hpp"
#include "numa_work_steal_pool/chase_lev_deque.hpp"

#include <cassert>
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace numa {
namespace {
void relax_cpu() noexcept {
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}
} // namespace

struct WorkStealPool::Lane {
    WorkStealPool& pool;
    ChaseLevDeque<Task*> queue;
    alignas(64) std::size_t victim;
    bool helping = false;

    Lane(WorkStealPool& parent, std::size_t capacity, std::size_t start)
        : pool(parent), queue(capacity), victim(start) {}
};

thread_local WorkStealPool::Lane* WorkStealPool::current_ = nullptr;

WorkStealPool::Scope::Scope(WorkStealPool& pool) noexcept : previous(current_) {
    if (previous && &previous->pool == &pool) {
        return; // Nested calls keep their owner's queue.
    }
    // Lane zero has one external owner at a time. Other concurrent callers
    // execute their own tree inline without blocking admission or allocating.
    current_ = pool.worker_count() && !pool.caller_busy_.test_and_set(std::memory_order_acquire)
                   ? pool.lanes_.front().get()
                   : nullptr;
}

WorkStealPool::Scope::~Scope() {
    if (current_ && current_ != previous) {
        current_->pool.caller_busy_.clear(std::memory_order_release);
    }
    current_ = previous;
}

std::size_t WorkStealPool::default_workers() noexcept {
    const auto count = std::thread::hardware_concurrency();
    return count > 0 ? count - 1 : 0;
}

WorkStealPool::WorkStealPool(std::size_t workers, std::size_t spin_iterations,
                             std::size_t queue_capacity)
    : spin_iterations_(spin_iterations) {
    workers_.reserve(workers);
    lanes_.reserve(workers + 1);
    for (std::size_t i = 0; i <= workers; ++i) {
        lanes_.push_back(std::make_unique<Lane>(*this, queue_capacity, i));
    }
    try {
        for (std::size_t i = 1; i <= workers; ++i) {
            workers_.emplace_back([this, i] { worker_loop(*lanes_[i]); });
        }
    } catch (...) {
        shutdown();
        throw;
    }
}

WorkStealPool::~WorkStealPool() { shutdown(); }

void WorkStealPool::shutdown() noexcept {
    // All submissions are synchronous. Their joins have already drained
    // every frame by the time the pool's lifetime ends.
    stopping_.store(true, std::memory_order_relaxed);
    wake();
    for (auto& worker : workers_) {
        worker.join();
    }
}

void WorkStealPool::wake() noexcept {
    // Advance even if nobody is waiting. A worker registering just after
    // this publication acquires it before scanning the queues again.
    auto old = epoch_.load(std::memory_order_relaxed);
    while (!epoch_.compare_exchange_weak(old, (old | waiting) + 1u,
                                         std::memory_order_release,
                                         std::memory_order_relaxed)) {}
    if (old & waiting) {
        epoch_.notify_all();
    }
}

bool WorkStealPool::publish(Task& task, bool root) noexcept {
    if (!current_ || !current_->queue.owner_push_bottom(&task)) {
        return false;
    }
    if (root || (epoch_.load(std::memory_order_relaxed) & waiting)) {
        wake();
    }
    return true;
}

void WorkStealPool::execute(Task& task) noexcept {
    try {
        task.invoke(task.argument);
    } catch (...) {
        task.error = std::current_exception();
    }
    // This is the last access. The owner can retire the frame immediately.
    task.done.store(true, std::memory_order_release);
}

bool WorkStealPool::try_steal(Lane& lane) noexcept {
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        Lane& target = *lanes_[lane.victim];
        if (++lane.victim == lanes_.size()) {
            lane.victim = 0;
        }
        if (&target != &lane) {
            if (auto task = target.queue.thief_steal_top()) {
                execute(**task);
                return true;
            }
        }
    }
    return false;
}

void WorkStealPool::join(Task& task) noexcept {
    Lane& lane = *current_;
    // Recursive joins already retired all younger frames. A thief taking
    // this one must also have taken every older entry from the top.
    if (auto local = lane.queue.owner_pop_bottom()) {
        assert(*local == &task);
        execute(**local);
        return;
    }
    std::size_t spins = 0;
    while (!task.done.load(std::memory_order_acquire)) {
        // Limit the stack to one extra helping tree while joining.
        if (!lane.helping) {
            lane.helping = true;
            const bool worked = try_steal(lane);
            lane.helping = false;
            if (worked) {
                spins = 0;
                continue;
            }
        }
        if (spins < spin_iterations_) {
            ++spins;
            relax_cpu();
        } else {
            std::this_thread::yield();
        }
    }
}

void WorkStealPool::worker_loop(Lane& lane) noexcept {
    current_ = &lane;
    std::size_t spins = 0;
    for (;;) {
        if (stopping_.load(std::memory_order_relaxed)) {
            break;
        }
        if (try_steal(lane)) {
            spins = 0;
        } else if (spins < spin_iterations_) {
            ++spins;
            relax_cpu();
        } else {
            // Register before the last scan. A concurrent wake changes
            // the generation, so wait cannot sleep through that wake.
            const auto seen = epoch_.fetch_or(waiting, std::memory_order_acquire) | waiting;
            if (stopping_.load(std::memory_order_relaxed)) {
                break;
            }
            if (!try_steal(lane)) {
                epoch_.wait(seen, std::memory_order_acquire);
            }
            spins = 0;
        }
    }
    current_ = nullptr;
}

} // namespace numa
