#pragma once

#include "mxr/io.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace mxr::detail {

struct Read {
    const Source* source{};
    std::uint64_t offset{};
    Buffer destination{};

    void run() const {
        if (source) source->read_at(offset, destination);
    }
};

struct Requests {
    Read first;
    Read second{};
    void run() const {
        first.run();
        second.run();
    }
};

// Exactly one job can be outstanding. No per-stripe futures or task queue.
class Prefetch {
    std::mutex mutex_;
    std::condition_variable changed_;
    Requests job_{};
    std::exception_ptr failure_;
    bool busy_ = false;
    bool stopping_ = false;
    std::thread worker_;

    void loop() {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [&] { return busy_ || stopping_; });
            if (stopping_) return;
            lock.unlock();
            try {
                job_.run();
            } catch (...) {
                failure_ = std::current_exception();
            }
            lock.lock();
            busy_ = false;
            changed_.notify_one();
        }
    }

public:
    Prefetch() : worker_([this] { loop(); }) {}
    ~Prefetch() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_one();
        worker_.join();
    }
    void submit(Requests reads) {
        {
            std::lock_guard lock(mutex_);
            job_ = reads;
            failure_ = nullptr;
            busy_ = true;
        }
        changed_.notify_one();
    }
    std::exception_ptr wait() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return !busy_; });
        return failure_;
    }
};

struct Stripe {
    std::uint64_t row;
    std::size_t count;
    Buffer codes;
    Buffer scales;
    Buffer packed;
};

class Pipeline {
    Buffer workspace_;
    const Header& h_;
    Prefetch& worker_;
    std::size_t capacity_;

    Stripe stripe(std::uint64_t row, std::uint64_t end, unsigned bank) const {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(capacity_, end - row));
        auto area = workspace_.subspan(bank * (workspace_.size() / 2), workspace_.size() / 2);
        const auto codes = area.first(n * h_.shape.row_dim);
        area = area.subspan(codes.size());
        const auto scales = area.first(n * h_.scales_per_row());
        const auto packed = area.subspan(scales.size(), n * static_cast<std::size_t>(h_.row_stride_bytes));
        return {row, n, codes, scales, packed};
    }

public:
    Pipeline(Buffer workspace, const Header& h, Prefetch& worker)
        : workspace_(workspace), h_(h), worker_(worker),
          capacity_(static_cast<std::size_t>((workspace.size() / 2) /
                                             (h.data_per_row() + h.row_stride_bytes))) {
        if (capacity_ == 0)
            throw std::length_error("workspace cannot hold two staged rows");
    }

    template<class Load, class Consume>
    void run(std::uint64_t begin, std::uint64_t end, Load load, Consume consume) {
        if (begin == end) return;
        unsigned bank = 0;
        auto current = stripe(begin, end, bank);
        load(current).run();
        while (current.row + current.count < end) {
            bank ^= 1;
            auto next = stripe(current.row + current.count, end, bank);
            worker_.submit(load(next));
            try {
                consume(current);
            } catch (...) {
                // The user may free an input immediately after an error.
                worker_.wait();
                throw;
            }
            if (auto failure = worker_.wait()) std::rethrow_exception(failure);
            current = next;
        }
        consume(current);
    }
};

} // namespace mxr::detail
