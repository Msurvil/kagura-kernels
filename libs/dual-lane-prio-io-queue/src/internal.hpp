// SPDX-License-Identifier: MIT
#pragma once

#include <dual_lane/scheduler.hpp>

#include <atomic>
#include <list>
#ifdef _WIN32
#include <windows.h>
#endif

namespace dual_lane::detail {

struct Lifetime {
    std::atomic<std::size_t> requests{};
    std::atomic<std::size_t> buffers{};
};

using RequestPtr = std::shared_ptr<Request>;
using Requests = std::list<RequestPtr>;

struct Request
#ifdef _WIN32
    : OVERLAPPED
#endif
{
    Request(std::weak_ptr<Channel> owner, std::shared_ptr<Lifetime> lifetime,
            std::uint64_t offset, std::size_t size, std::uint64_t epoch);
    ~Request();

    const std::weak_ptr<Channel> owner;
    const std::shared_ptr<Lifetime> lifetime;
    const std::uint64_t offset;
    const std::size_t size;
    const std::uint64_t epoch;

    // Only the owning lane moves or removes a list entry, under its own lock.
    enum class Phase { Queued, Active, Done };
    Phase phase = Phase::Queued;
    Requests::iterator position;
    std::atomic<bool> cancelled{};
#ifdef _WIN32
    std::atomic<bool> issued{};
#endif
    std::shared_ptr<std::byte[]> storage;
    IoResult result;
    std::atomic<bool> ready{};
};

struct Completion {
    Request* request;
    std::size_t bytes;
    std::error_code error;
};

class NativeFile {
public:
    NativeFile(const std::filesystem::path& path, Lane lane, std::size_t workers);
    ~NativeFile();
    NativeFile(const NativeFile&) = delete;
    NativeFile& operator=(const NativeFile&) = delete;

    // On IOCP the next completion can belong to any worker in this lane.
    Completion read(RequestPtr request) const noexcept;
    void cancel(Request& request) const noexcept;

private:
#ifdef _WIN32
    HANDLE file_;
    HANDLE port_;
#else
    int fd_;
#endif
};

} // namespace dual_lane::detail
