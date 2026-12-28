// SPDX-License-Identifier: MIT
#include "engine.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <limits>
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace slab_io::detail {
namespace {

[[noreturn]] void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

struct RingFd {
    RingFd(std::size_t depth, io_uring_params& params) {
        if (depth > std::numeric_limits<unsigned>::max())
            throw std::system_error(std::make_error_code(std::errc::invalid_argument), "ring depth");
        fd = static_cast<int>(::syscall(SYS_io_uring_setup, static_cast<unsigned>(depth), &params));
        if (fd < 0) fail("io_uring_setup");
    }
    RingFd(const RingFd&) = delete;
    RingFd& operator=(const RingFd&) = delete;
    ~RingFd() { ::close(fd); }

    void check_read_support() const {
        constexpr unsigned count = 256;
        alignas(io_uring_probe) std::byte data[sizeof(io_uring_probe) + count * sizeof(io_uring_probe_op)]{};
        auto* probe = reinterpret_cast<io_uring_probe*>(data);
        if (::syscall(SYS_io_uring_register, fd, IORING_REGISTER_PROBE, probe, count) < 0)
            fail("io_uring probe");
        for (unsigned i = 0; i < probe->ops_len; ++i) {
            if (probe->ops[i].op == IORING_OP_READ && (probe->ops[i].flags & IO_URING_OP_SUPPORTED))
                return;
        }
        throw std::system_error(std::make_error_code(std::errc::not_supported), "IORING_OP_READ");
    }

    int fd;
};

class Mapping {
public:
    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() {
        if (ptr_ != MAP_FAILED) ::munmap(ptr_, size_);
    }
    void map(int fd, std::size_t size, off_t offset) {
        size_ = size;
        ptr_ = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
        if (ptr_ == MAP_FAILED) fail("io_uring mmap");
    }
    template<class T>
    T* at(std::size_t offset) const noexcept {
        return reinterpret_cast<T*>(static_cast<std::byte*>(ptr_) + offset);
    }

private:
    void* ptr_ = MAP_FAILED;
    std::size_t size_ = 0;
};

// One userspace producer and consumer. The kernel consumes SQEs synchronously
// during enter (no SQPOLL) and can publish CQEs from other CPUs at any time.
class UringEngine final : public Engine {
public:
    UringEngine(int file, const ReaderOptions& options)
        : file_(file), depth_(options.queue_depth), waiting_(task_capacity(options)),
          ring_(depth_, params_) {
        static_assert(std::atomic_ref<unsigned>::is_always_lock_free);
        ring_.check_read_support();
        const auto& sq = params_.sq_off;
        const auto& cq = params_.cq_off;
        const auto sq_bytes = sq.array + params_.sq_entries * sizeof(unsigned);
        const auto cq_bytes = cq.cqes + params_.cq_entries * sizeof(io_uring_cqe);
        const bool shared = (params_.features & IORING_FEAT_SINGLE_MMAP) != 0;
        sq_map_.map(ring_.fd, shared ? std::max(sq_bytes, cq_bytes) : sq_bytes, IORING_OFF_SQ_RING);
        if (!shared) cq_map_.map(ring_.fd, cq_bytes, IORING_OFF_CQ_RING);
        entries_.map(ring_.fd, params_.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
        auto& completion_map = shared ? sq_map_ : cq_map_;
        sq_tail_ = sq_map_.at<unsigned>(sq.tail);
        sq_mask_ = *sq_map_.at<unsigned>(sq.ring_mask);
        sqes_ = entries_.at<io_uring_sqe>(0);
        auto* array = sq_map_.at<unsigned>(sq.array);
        for (unsigned i = 0; i < params_.sq_entries; ++i) array[i] = i;

        cq_head_ = completion_map.at<unsigned>(cq.head);
        cq_tail_ = completion_map.at<unsigned>(cq.tail);
        cq_mask_ = *completion_map.at<unsigned>(cq.ring_mask);
        cqes_ = completion_map.at<io_uring_cqe>(cq.cqes);
    }

    ~UringEngine() override {
        // Discard the unsent suffix. Keep buffers alive until all submitted
        // reads have completed, even if the application never called wait_all.
        while (active_) {
            if (consume()) continue;
            if (enter(0, 1) < 0) {
                pollfd item{ring_.fd, POLLIN, 0};
                ::poll(&item, 1, -1);
            }
        }
    }

    Backend kind() const noexcept override { return Backend::io_uring; }
    void submit(std::span<Task* const> tasks) override {
        for (auto* task : tasks) waiting_.push(task);
        dispatch();
    }
    Task* reap(bool wait) override {
        Task* task;
        while (!(task = consume())) {
            if (!wait) return nullptr;
            if (enter(0, 1) < 0) fail("io_uring wait");
        }
        dispatch();
        return task;
    }

private:
    int enter(unsigned count, unsigned minimum) const noexcept {
        long result;
        do {
            result = ::syscall(SYS_io_uring_enter, ring_.fd, count, minimum,
                               minimum ? IORING_ENTER_GETEVENTS : 0, nullptr, 0UL);
        } while (result < 0 && errno == EINTR);
        return static_cast<int>(result);
    }

    void dispatch() {
        unsigned count = static_cast<unsigned>(std::min(waiting_.size(), depth_ - active_));
        if (!count) return;
        for (unsigned i = 0; i < count; ++i) {
            Task* task = waiting_.pop();
            auto& entry = sqes_[tail_++ & sq_mask_];
            entry = {};
            entry.opcode = IORING_OP_READ;
            entry.fd = file_;
            entry.off = task->offset;
            entry.addr = reinterpret_cast<std::uintptr_t>(task->buffer);
            entry.len = static_cast<unsigned>(task->padded);
            entry.user_data = reinterpret_cast<std::uintptr_t>(task);
        }
        std::atomic_ref(*sq_tail_).store(tail_, std::memory_order_release);
        while (count) {
            const int submitted = enter(count, 0);
            if (submitted < 0) fail("io_uring submit");
            if (!submitted)
                throw std::system_error(std::make_error_code(std::errc::io_error), "empty submission");
            count -= static_cast<unsigned>(submitted);
            active_ += static_cast<unsigned>(submitted);
        }
    }

    Task* consume() noexcept {
        if (head_ == std::atomic_ref(*cq_tail_).load(std::memory_order_acquire)) return nullptr;
        const auto& entry = cqes_[head_ & cq_mask_];
        auto* task = reinterpret_cast<Task*>(static_cast<std::uintptr_t>(entry.user_data));
        if (entry.res < 0) task->error = {-entry.res, std::generic_category()};
        else task->transferred = static_cast<std::size_t>(entry.res);
        std::atomic_ref(*cq_head_).store(++head_, std::memory_order_release);
        --active_;
        return task;
    }

    const int file_;
    const std::size_t depth_;
    Queue<Task> waiting_;
    io_uring_params params_{};
    RingFd ring_;
    Mapping sq_map_, cq_map_, entries_;
    unsigned* sq_tail_;
    unsigned* cq_head_;
    unsigned* cq_tail_;
    io_uring_sqe* sqes_;
    io_uring_cqe* cqes_;
    unsigned sq_mask_, cq_mask_;
    unsigned tail_ = 0, head_ = 0;
    std::size_t active_ = 0;
};

} // namespace

std::unique_ptr<Engine> make_uring(int fd, const ReaderOptions& options) {
    return std::make_unique<UringEngine>(fd, options);
}

} // namespace slab_io::detail
