// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>

namespace nvme {

inline constexpr std::size_t alignment = 4096;
enum class Backend { IOCP, IoRing, PosixFallback };
enum class Lane { Demand, Prefetch };
enum class Submit { accepted, invalid, stale, full };
enum class Status { success, cancelled, short_read, io_error };

struct Options {
#ifdef _WIN32
    Backend backend = Backend::IOCP;
#else
    Backend backend = Backend::PosixFallback;
#endif
    std::size_t chunk_size = 512 * 1024;
    std::size_t queue_depth = 16;  // Concurrent chunk reads per lane.
    std::size_t max_requests = 64; // Accepted, including in-flight requests, per lane.
};

// Optional storage helper. Pinned application memory works too.
class AlignedBuffer {
public:
    explicit AlignedBuffer(std::size_t bytes)
        : data_(static_cast<std::byte*>(::operator new(bytes, std::align_val_t{alignment}))),
          size_(bytes) {}
    ~AlignedBuffer() { ::operator delete(data_, std::align_val_t{alignment}); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    std::span<std::byte> span() noexcept { return {data_, size_}; }

private:
    std::byte* data_;
    std::size_t size_;
};

struct Result {
    Status status = Status::success;
    std::size_t bytes = 0; // Sum of chunks delivered to the handler.
    std::uint32_t native_error = 0; // errno, Win32 error or IoRing HRESULT.
};

// Called serially by the owning lane's poller, without locks. The lanes can
// call the same handler concurrently. Keep callbacks short and nonblocking.
struct Handler {
    virtual ~Handler() = default;
    virtual void on_chunk(std::uint64_t id, std::uint32_t index, std::uint64_t file_offset,
                          std::uint32_t bytes, std::byte* data) noexcept = 0;
    virtual void on_done(std::uint64_t id, Result result) noexcept = 0;
};

struct Request {
    std::uint64_t id;
    std::uint64_t offset;
    std::span<std::byte> buffer;
    Handler* handler;
    std::uint64_t generation = 0; // Required for Prefetch, ignored for Demand.
};

class Reader {
public:
    // Both disjoint regions must stay alive until destruction. Each request
    // borrows an aligned, exclusive subspan of its lane's region until on_done.
    Reader(const char* path, std::span<std::byte> demand, std::span<std::byte> prefetch,
           Options options = {});
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    Backend backend() const noexcept;
    // Thread safe. Rejected requests never get callbacks. Every accepted
    // request gets exactly one on_done, after all its chunk callbacks.
    [[nodiscard]] Submit submit(Lane lane, Request request) noexcept;
    std::uint64_t prefetch_generation() const noexcept;
    // Invalidates all earlier generations and returns the new one immediately.
    // An already-dispatched callback may still run. Wait for on_done to reuse memory.
    std::uint64_t cancel_prefetch() noexcept;
    void wait_idle(Lane lane);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nvme
