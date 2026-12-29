#pragma once

#include "backend.hpp"

#include <condition_variable>
#include <thread>
#include <utility>

namespace split_reap::detail {

struct Work {
    Work* next{};
    SlotPool<Work>* owner{};
    IoCompletion completion;
    std::uint64_t offset{};
    std::span<std::byte> destination;
};

// A slot belongs to exactly one of the free list, pending FIFO, worker,
// or completed FIFO. The same link is reused in all three lists.
class WorkQueue {
public:
    void push(Work* work);
    Work* take();
    void close();
    std::optional<IoCompletion> reap(Timeout timeout);

private:
    Work* pop_locked();

    std::mutex mutex_;
    std::condition_variable changed_;
    Work* first_ = nullptr;
    Work* last_ = nullptr;
    bool closed_ = false;
};

struct SimulatedReader {
    SimulatedDevice device;
    void operator()(Work& work) const noexcept;
};

template<class Reader>
class Worker {
public:
    Worker(Lane lane, std::size_t depth, WorkQueue& ready, Reader reader)
        : pool_(lane, depth), ready_(ready), reader_(std::move(reader)),
          thread_([this] { run(); }) {}

    ~Worker() {
        pending_.close();
        thread_.join();
    }

    Submission submit(std::uint64_t offset, std::span<std::byte> destination) {
        auto* work = pool_.acquire();
        if (!work) {
            return {SubmitStatus::QueueFull, {}};
        }
        work->owner = &pool_;
        work->offset = offset;
        work->destination = destination;
        const auto token = work->completion.token;
        pending_.push(work);
        return {SubmitStatus::Accepted, token};
    }

private:
    void run() {
        while (auto* work = pending_.take()) {
            reader_(*work);
            ready_.push(work);
        }
    }

    SlotPool<Work> pool_;
    WorkQueue pending_;
    WorkQueue& ready_;
    Reader reader_;
    std::thread thread_;
};

template<class Reader>
class WorkerLane final : public Backend {
public:
    WorkerLane(Lane lane, std::size_t depth, Reader reader)
        : worker_(lane, depth, ready_, std::move(reader)) {}

    Submission submit(std::uint64_t offset, std::span<std::byte> destination) override {
        return worker_.submit(offset, destination);
    }

    std::optional<IoCompletion> reap(Timeout timeout) override {
        return ready_.reap(timeout);
    }

private:
    WorkQueue ready_;
    Worker<Reader> worker_;
};

} // namespace split_reap::detail
