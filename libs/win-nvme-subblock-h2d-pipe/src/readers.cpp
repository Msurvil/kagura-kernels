#include "engine.hpp"

#include <algorithm>
#include <cstring>
#include <system_error>
#include <type_traits>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace nvme_pipe::detail {

void Engine::open_file(const std::filesystem::path& path) {
#ifdef _WIN32
    file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                "CreateFileW");
    }
    port_ = CreateIoCompletionPort(file_, nullptr, 0, 1);
    if (!port_) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                "CreateIoCompletionPort");
    }
#else
    static_assert(sizeof(off_t) >= 8);
    file_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file_ < 0) {
        throw std::system_error(errno, std::generic_category(), "open");
    }
#endif
}

void Engine::start_readers() {
    if (memory_) {
        readers_[0] = std::thread(&Engine::memory_loop, this);
        return;
    }
#ifdef _WIN32
    readers_[0] = std::thread(&Engine::file_loop, this);
#else
    for (std::size_t i = 0; i < config_.queue_depth; ++i) {
        readers_[i] = std::thread(&Engine::file_loop, this);
    }
#endif
}

void Engine::stop_readers() noexcept {
#ifdef _WIN32
    // No operations are in flight. Closing the port also wakes a blocked
    // collector if the kernel cannot queue the shutdown packet.
    const bool closed = port_ && !PostQueuedCompletionStatus(port_, 0, 0, nullptr);
    if (closed) {
        CloseHandle(port_);
    }
#endif
    for (auto& reader : readers_) {
        if (reader.joinable()) {
            reader.join();
        }
    }
#ifdef _WIN32
    if (port_ && !closed) {
        CloseHandle(port_);
    }
    if (file_ != INVALID_HANDLE_VALUE) {
        CloseHandle(file_);
    }
#else
    if (file_ >= 0) {
        ::close(file_);
    }
#endif
}

void Engine::issue(std::size_t index) noexcept {
    auto& slot = slots_[index];
    if (memory_) {
        const auto& model = source_.latency;
        if (modeled_reads_++ == 0) {
            model_time_ = Clock::now();
            lane_ends_.fill(model_time_);
        }
        auto lane = std::min_element(lane_ends_.begin(), lane_ends_.begin() + model.lanes);
        *lane = std::max(model_time_, *lane) + model.per_read;
        if (slot.block.index == 0) {
            *lane += model.first_extra;
        }
        slot.deadline = *lane;
        readers_cv_.notify_one();
        return;
    }

#ifdef _WIN32
    auto& op = slot.op;
    op.overlapped = {};
    op.index = index;
    op.overlapped.Offset = static_cast<DWORD>(slot.block.read_offset);
    op.overlapped.OffsetHigh = static_cast<DWORD>(slot.block.read_offset >> 32);
    // Even synchronous success delivers an IOCP packet. Only immediate
    // failures other than IO_PENDING need to be published directly.
    if (!ReadFile(file_, buffer(index), static_cast<DWORD>(slot.block.read_size),
                  nullptr, &op.overlapped)) {
        const auto error = GetLastError();
        if (error != ERROR_IO_PENDING) {
            publish(index, 0, error == ERROR_HANDLE_EOF ? 0 : static_cast<int>(error));
        }
    }
#else
    pending_.push(index);
    readers_cv_.notify_one();
#endif
}

void Engine::publish(std::size_t index, std::size_t bytes, int error) noexcept {
    auto& slot = slots_[index];
    slot.native_error = error;
    slot.status = Status::ok;
    if (error != 0) {
        slot.status = Status::read_error;
    } else if (bytes < slot.block.slice_offset + slot.block.slice_size) {
        slot.status = Status::short_read;
    }
    slot.phase = Phase::queued;
    completed_.push(index);
    dispatcher_cv_.notify_one();
}

void Engine::file_loop() noexcept {
#ifdef _WIN32
    static_assert(std::is_standard_layout_v<NativeOp>);
    for (;;) {
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        OVERLAPPED* overlapped = nullptr;
        const auto ok = GetQueuedCompletionStatus(port_, &bytes, &key, &overlapped, INFINITE);
        const auto error = ok ? ERROR_SUCCESS : GetLastError();
        if (!overlapped) {
            return;
        }
        std::lock_guard lock(mutex_);
        const auto index = reinterpret_cast<NativeOp*>(overlapped)->index;
        publish(index, bytes, error == ERROR_HANDLE_EOF ? 0 : static_cast<int>(error));
    }
#else
    std::unique_lock lock(mutex_);
    for (;;) {
        readers_cv_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
        if (stopping_) {
            return;
        }
        const auto index = pending_.pop();
        const auto& block = slots_[index].block;
        lock.unlock();
        std::size_t bytes = 0;
        int error = 0;
        while (bytes < block.slice_offset + block.slice_size) {
            const auto n = ::pread(file_, buffer(index) + bytes, block.read_size - bytes,
                                   static_cast<off_t>(block.read_offset + bytes));
            if (n > 0) {
                bytes += static_cast<std::size_t>(n);
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                error = errno;
                break;
            }
        }
        lock.lock();
        publish(index, bytes, error);
    }
#endif
}

void Engine::memory_loop() noexcept {
    std::unique_lock lock(mutex_);
    for (;;) {
        readers_cv_.wait(lock, [this] { return stopping_ || modeled_reads_ != 0; });
        if (stopping_) {
            return;
        }

        // Compare the modeled deadlines even if the host slept through
        // several of them. A newly issued read may shorten the next wait.
        std::size_t index = config_.queue_depth;
        for (std::size_t i = 0; i < config_.queue_depth; ++i) {
            const auto& candidate = slots_[i];
            if (candidate.phase != Phase::reading) {
                continue;
            }
            if (index == config_.queue_depth || candidate.deadline < slots_[index].deadline ||
                (candidate.deadline == slots_[index].deadline &&
                 candidate.generation < slots_[index].generation)) {
                index = i;
            }
        }
        assert(index < config_.queue_depth);
        const auto& slot = slots_[index];
        if (Clock::now() < slot.deadline) {
            readers_cv_.wait_until(lock, slot.deadline);
            continue;
        }
        model_time_ = slot.deadline;
        --modeled_reads_;
        const auto& block = slot.block;
        lock.unlock();
        std::size_t bytes = 0;
        if (block.read_offset < source_.bytes.size()) {
            const auto offset = static_cast<std::size_t>(block.read_offset);
            bytes = std::min(block.read_size, source_.bytes.size() - offset);
            std::memcpy(buffer(index), source_.bytes.data() + offset, bytes);
        }
        lock.lock();
        publish(index, bytes);
    }
}

} // namespace nvme_pipe::detail
