#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace vnni_draft::detail {

// A session has one producer. Workers sleep between generations. The callback
// lives on the producer's stack until all workers have acknowledged completion.
class Team {
public:
    Team(std::size_t threads, std::size_t tile) : threads_(threads), tile_(tile) {
        workers_.reserve(threads - 1);
        try {
            for (std::size_t i = 1; i < threads; ++i)
                workers_.emplace_back([this, i] { worker(i); });
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~Team() { shutdown(); }

    template<class F>
    void run(std::size_t rows, const F& func) {
        if (threads_ == 1 || rows <= tile_) {
            func(0, rows, 0);
            return;
        }
        {
            std::lock_guard lock(mutex_);
            rows_ = rows;
            arg_ = &func;
            call_ = [](const void* arg, std::size_t begin, std::size_t end, std::size_t id) {
                (*static_cast<const F*>(arg))(begin, end, id);
            };
            pending_ = threads_ - 1;
            ++generation_;
        }
        work_.notify_all();
        execute(0);
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
    }

private:
    void execute(std::size_t id) const {
        const std::size_t tiles = 1 + (rows_ - 1) / tile_;
        for (std::size_t t = id; t < tiles; t += threads_) {
            const auto first = t * tile_;
            call_(arg_, first, first + std::min(tile_, rows_ - first), id);
        }
    }

    void worker(std::size_t id) {
        std::uint64_t seen = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            work_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
            lock.unlock();
            execute(id);
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

    void shutdown() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        work_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

    const std::size_t threads_, tile_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable work_, done_;
    bool stopping_ = false;
    std::uint64_t generation_ = 0;
    std::size_t rows_ = 0, pending_ = 0;
    const void* arg_ = nullptr;
    void (*call_)(const void*, std::size_t, std::size_t, std::size_t) = nullptr;
};

} // namespace vnni_draft::detail
