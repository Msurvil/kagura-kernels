// SPDX-License-Identifier: MIT
#include "subblock/file_engine.hpp"

#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <condition_variable>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <thread>
#include <unistd.h>
#endif

namespace subblock {

#ifdef _WIN32

struct FileEngine::Impl {
    std::vector<OVERLAPPED> operations;
    HANDLE file;
    HANDLE port;

    Impl(const std::filesystem::path& path, std::size_t depth)
        : operations(depth),
          file(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr)) {
        if (file == INVALID_HANDLE_VALUE) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "CreateFileW");
        }
        port = CreateIoCompletionPort(file, nullptr, 0, 1);
        if (!port) {
            const auto error = GetLastError();
            CloseHandle(file);
            throw std::system_error(static_cast<int>(error), std::system_category(),
                                    "CreateIoCompletionPort");
        }
    }

    ~Impl() {
        CloseHandle(file);
        CloseHandle(port);
    }

    static Completion failure(std::size_t slot, DWORD error) noexcept {
        return {slot, 0, error == ERROR_HANDLE_EOF ? 0 : static_cast<int>(error)};
    }

    std::optional<Completion> submit(ReadOp op) noexcept {
        auto& operation = operations[op.slot];
        operation = {};
        operation.Offset = static_cast<DWORD>(op.block.read_offset);
        operation.OffsetHigh = static_cast<DWORD>(op.block.read_offset >> 32);
        if (!ReadFile(file, op.buffer.data(), static_cast<DWORD>(op.buffer.size()),
                      nullptr, &operation)) {
            const auto error = GetLastError();
            if (error != ERROR_IO_PENDING) {
                return failure(op.slot, error);
            }
        }
        // The default IOCP mode queues a packet even for synchronous success.
        return std::nullopt;
    }

    Completion wait() noexcept {
        OVERLAPPED* operation = nullptr;
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &operation, INFINITE);
        const auto error = ok ? ERROR_SUCCESS : GetLastError();
        if (!operation) {
            std::terminate(); // A private, live port with infinite timeout always returns a packet.
        }
        const auto slot = static_cast<std::size_t>(operation - operations.data());
        return ok ? Completion{slot, bytes} : failure(slot, error);
    }
};

#else

namespace {

// Both rings are protected by the same mutex. At most depth operations
// exist across the input ring, workers and output ring combined.
template<class T>
class Ring {
public:
    explicit Ring(std::size_t capacity) : items_(capacity) {}
    bool empty() const noexcept { return size_ == 0; }
    void push(T value) noexcept {
        assert(size_ < items_.size());
        items_[(head_ + size_) % items_.size()] = value;
        ++size_;
    }
    T pop() noexcept {
        assert(!empty());
        const auto value = items_[head_];
        head_ = (head_ + 1) % items_.size();
        --size_;
        return value;
    }

private:
    std::vector<T> items_;
    std::size_t head_ = 0;
    std::size_t size_ = 0;
};

Completion read_at(int fd, const ReadOp& op) noexcept {
    static_assert(sizeof(off_t) >= 8);
    constexpr auto max_io = static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())
                            / sector_bytes * sector_bytes;
    std::size_t total = 0;
    while (total < op.buffer.size()) {
        const auto n = ::pread(fd, op.buffer.data() + total,
                               std::min(max_io, op.buffer.size() - total),
                               static_cast<off_t>(op.block.read_offset + total));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return {op.slot, total, errno};
        }
        total += static_cast<std::size_t>(n);
        if (!n || total % sector_bytes || total >= op.block.prefix_bytes + op.block.byte_len) {
            break; // EOF padding is optional. Never issue a misaligned retry.
        }
    }
    return {op.slot, total};
}

} // namespace

struct FileEngine::Impl {
    Ring<ReadOp> pending;
    Ring<Completion> ready;
    std::mutex mutex;
    std::condition_variable work_available;
    std::condition_variable completion_available;
    bool stopping = false;
    std::vector<std::thread> workers;
    int fd;

    Impl(const std::filesystem::path& path, std::size_t depth)
        : pending(depth), ready(depth), fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "open");
        }
        try {
            workers.reserve(depth);
            for (std::size_t i = 0; i < depth; ++i) {
                workers.emplace_back([this] { worker(); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    void shutdown() noexcept {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        work_available.notify_all();
        for (auto& worker_thread : workers) {
            worker_thread.join();
        }
        ::close(fd);
    }

    ~Impl() { shutdown(); }

    void worker() noexcept {
        for (;;) {
            std::unique_lock lock(mutex);
            work_available.wait(lock, [this] { return stopping || !pending.empty(); });
            if (pending.empty()) {
                return;
            }
            const auto op = pending.pop();
            lock.unlock();
            const auto completion = read_at(fd, op);
            lock.lock();
            ready.push(completion);
            lock.unlock();
            completion_available.notify_one();
        }
    }

    std::optional<Completion> submit(ReadOp op) noexcept {
        {
            std::lock_guard lock(mutex);
            pending.push(op);
        }
        work_available.notify_one();
        return std::nullopt;
    }

    Completion wait() noexcept {
        std::unique_lock lock(mutex);
        completion_available.wait(lock, [this] { return !ready.empty(); });
        return ready.pop();
    }
};

#endif

FileEngine::FileEngine(const std::filesystem::path& path, std::size_t depth)
    : ReadEngine(depth), impl_(std::make_unique<Impl>(path, depth)) {}

FileEngine::~FileEngine() = default;

std::optional<Completion> FileEngine::submit(ReadOp op) noexcept { return impl_->submit(op); }
Completion FileEngine::wait() noexcept { return impl_->wait(); }

} // namespace subblock
