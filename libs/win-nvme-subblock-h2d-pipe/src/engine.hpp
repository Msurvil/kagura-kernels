#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "nvme_pipe/pipeline.hpp"

#include <array>
#include <cassert>
#include <condition_variable>
#include <mutex>
#include <new>
#include <optional>
#include <thread>

namespace nvme_pipe::detail {

// Rings contain pool indices. All mutations are under the engine mutex.
template<std::size_t Capacity>
class Ring {
public:
    bool empty() const noexcept { return size_ == 0; }
    std::size_t size() const noexcept { return size_; }

    void push(std::size_t value) noexcept {
        assert(size_ < Capacity);
        items_[(head_ + size_) % Capacity] = value;
        ++size_;
    }

    std::size_t pop() noexcept {
        assert(size_ != 0);
        const auto value = items_[head_];
        head_ = (head_ + 1) % Capacity;
        --size_;
        return value;
    }

private:
    std::array<std::size_t, Capacity> items_{};
    std::size_t head_ = 0;
    std::size_t size_ = 0;
};

struct Parent {
    RequestId id = invalid_request;
    std::optional<SubblockSplitter> cursor;
    StageCallback callback = nullptr;
    void* context = nullptr;
    std::uint64_t outstanding = 0; // Includes blocks still in the cursor
    RequestResult result;
    bool claimed = false;
};

using Clock = std::chrono::steady_clock;
enum class Phase { free, reading, queued, invoking, deferred };

#ifdef _WIN32
struct NativeOp {
    OVERLAPPED overlapped{};
    std::size_t index{};
};
#endif

struct Slot {
    Subblock block{};
    std::size_t parent = 0;
    std::uint64_t generation = 0;
    Phase phase = Phase::free;
    Status status = Status::ok;
    int native_error = 0;
    bool signaled = false;
    bool success = false;
    Clock::time_point deadline{};
#ifdef _WIN32
    NativeOp op;
#endif
};

struct AlignedDelete {
    void operator()(std::byte* ptr) const noexcept {
        ::operator delete(ptr, std::align_val_t{sector_size});
    }
};

class Engine {
public:
    Engine(PipelineConfig config, MemorySource source, const std::filesystem::path* file);
    ~Engine();

    RequestId submit(std::uint64_t offset, std::uint64_t length, StageCallback callback, void* context);
    bool ready(RequestId id);
    RequestResult wait(RequestId id);
    bool finish(std::size_t index, std::uint64_t generation, bool success) noexcept;

private:
    Parent* find(RequestId id) noexcept;
    void pump() noexcept;
    void retire(std::size_t index) noexcept;
    void dispatch() noexcept;
    void shutdown() noexcept;

    void open_file(const std::filesystem::path& file);
    void start_readers();
    void stop_readers() noexcept;
    void issue(std::size_t index) noexcept;
    void file_loop() noexcept;
    void memory_loop() noexcept;
    void publish(std::size_t index, std::size_t bytes, int error = 0) noexcept;
    std::byte* buffer(std::size_t index) const noexcept {
        return storage_.get() + index * config_.chunk_size;
    }

    const PipelineConfig config_;
    const MemorySource source_;
    const bool memory_;
    std::unique_ptr<std::byte, AlignedDelete> storage_;

    std::mutex mutex_;
    std::condition_variable readers_cv_;
    std::condition_variable dispatcher_cv_;
    std::condition_variable finished_cv_;
    bool stopping_ = false;
    bool closing_ = false;

    std::array<Parent, max_requests> parents_{};
    std::array<Slot, max_queue_depth> slots_{};
    Ring<max_requests> runnable_;
    Ring<max_queue_depth> free_;
    Ring<max_queue_depth> completed_;
    RequestId next_id_ = 1;
    std::uint64_t generation_ = 0;

    std::array<Clock::time_point, max_queue_depth> lane_ends_{};
    Clock::time_point model_time_{};
    std::size_t modeled_reads_ = 0;

#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE port_ = nullptr;
#else
    int file_ = -1;
    Ring<max_queue_depth> pending_;
#endif

    std::array<std::thread, max_queue_depth> readers_;
    std::thread dispatcher_;
};

} // namespace nvme_pipe::detail
