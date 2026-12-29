// SPDX-License-Identifier: MIT
#include "queue.hpp"

#include <cerrno>
#include <condition_variable>
#include <fcntl.h>
#include <mutex>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

namespace nvme::detail {
namespace {

struct File {
    explicit File(const char* path) : fd(::open(path, O_RDONLY | O_CLOEXEC | O_DIRECT)) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "open O_DIRECT");
    }
    ~File() { ::close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    int fd;
};

// Both FIFOs share the lane-local lock. The poller never has more than
// queue_depth slots outstanding across jobs, running calls and completions.
template<class T>
class Fifo {
public:
    explicit Fifo(std::size_t depth) : items_(depth) {}
    bool empty() const noexcept { return size_ == 0; }
    void push(T item) noexcept { items_[(head_ + size_++) % items_.size()] = item; }
    T pop() noexcept {
        auto item = items_[head_];
        head_ = (head_ + 1) % items_.size();
        --size_;
        return item;
    }
private:
    std::vector<T> items_;
    std::size_t head_ = 0;
    std::size_t size_ = 0;
};

struct Job {
    std::byte* data;
    std::uint32_t bytes;
    off_t offset;
    bool cancelled;
};

class PosixQueue final : public Queue {
public:
    PosixQueue(const char* path, std::size_t depth)
        : file_(path), jobs_(depth), ready_(depth), completed_(depth) {
        workers_.reserve(depth);
        try {
            for (std::size_t i = 0; i < depth; ++i)
                workers_.emplace_back(&PosixQueue::work, this);
        } catch (...) {
            stop();
            throw;
        }
    }
    ~PosixQueue() override { stop(); }

    void wake() noexcept override {
        {
            std::lock_guard lock(mutex_);
            notified_ = true;
        }
        event_.notify_one();
    }

    std::uint32_t read(std::size_t slot, std::byte* data, std::uint32_t bytes,
                       std::uint64_t offset) noexcept override {
        {
            std::lock_guard lock(mutex_);
            jobs_[slot] = {data, bytes, static_cast<off_t>(offset), false};
            ready_.push(slot);
        }
        work_ready_.notify_one();
        return 0;
    }

    void cancel(std::size_t slot) noexcept override {
        std::lock_guard lock(mutex_);
        jobs_[slot].cancelled = true;
    }

    Completion wait() noexcept override {
        std::unique_lock lock(mutex_);
        event_.wait(lock, [this] { return notified_ || !completed_.empty(); });
        notified_ = false;
        return completed_.empty() ? Completion{} : completed_.pop();
    }

private:
    void stop() noexcept {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        work_ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

    void work() noexcept {
        for (;;) {
            std::unique_lock lock(mutex_);
            work_ready_.wait(lock, [this] { return stopping_ || !ready_.empty(); });
            if (stopping_) return;
            const auto slot = ready_.pop();
            const auto job = jobs_[slot];
            lock.unlock();

            // A running pread cannot be portably interrupted. The poller
            // rechecks generation even for successful kernel completions.
            Completion result{slot};
            if (job.cancelled) {
                result.error = ECANCELED;
            } else {
                ssize_t n;
                do {
                    n = ::pread(file_.fd, job.data, job.bytes, job.offset);
                } while (n < 0 && errno == EINTR);
                if (n < 0) result.error = static_cast<std::uint32_t>(errno);
                else result.bytes = static_cast<std::uint32_t>(n);
            }
            lock.lock();
            completed_.push(result);
            lock.unlock();
            event_.notify_one();
        }
    }

    File file_;
    std::mutex mutex_;
    std::condition_variable work_ready_;
    std::condition_variable event_;
    std::vector<Job> jobs_;
    Fifo<std::size_t> ready_;
    Fifo<Completion> completed_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
    bool notified_ = false;
};

} // namespace

Queues open_queues(const char* path, std::span<std::byte>, std::span<std::byte>,
                   const Options& options) {
    return {Backend::PosixFallback, std::make_unique<PosixQueue>(path, options.queue_depth),
            std::make_unique<PosixQueue>(path, options.queue_depth)};
}
} // namespace nvme::detail
