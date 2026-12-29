#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <windows.h>

#include "backend.hpp"

#include <utility>

namespace split_reap::detail {
namespace {

std::error_code native_error(DWORD code) noexcept {
    return {static_cast<int>(code), std::system_category()};
}

class Handle {
public:
    Handle(HANDLE value, const char* operation) : value_(value) {
        if (!value || value == INVALID_HANDLE_VALUE) {
            throw std::system_error(native_error(GetLastError()), operation);
        }
    }

    Handle(Handle&& other) noexcept : value_(std::exchange(other.value_, nullptr)) {}
    ~Handle() {
        if (value_) {
            CloseHandle(value_);
        }
    }

    HANDLE get() const noexcept { return value_; }

private:
    HANDLE value_;
};

// The kernel returns the address of the base subobject in the completion packet.
struct Request : OVERLAPPED {
    Request* next{};
    IoCompletion completion;
};

class IocpLane final : public Backend {
public:
    IocpLane(Lane lane, std::size_t depth, Handle file)
        : pool_(lane, depth), file_(std::move(file)),
          port_(CreateIoCompletionPort(file_.get(), nullptr, 0, 0), "CreateIoCompletionPort") {}

    ~IocpLane() override {
        if (!pool_.drained()) {
            CancelIoEx(file_.get(), nullptr);
            // Cancellation itself is asynchronous. Keep every OVERLAPPED alive
            // through its final packet, including reads that won the race.
            while (!pool_.drained()) {
                dequeue(INFINITE);
            }
        }
    }

    Submission submit(std::uint64_t offset, std::span<std::byte> destination) override {
        auto* request = pool_.acquire();
        if (!request) {
            return {SubmitStatus::QueueFull, {}};
        }
        static_cast<OVERLAPPED&>(*request) = {};
        request->Offset = static_cast<DWORD>(offset);
        request->OffsetHigh = static_cast<DWORD>(offset >> 32);
        const auto token = request->completion.token;

        // Synchronous successes also generate a packet. Only a non-pending
        // failure needs an explicit packet to deliver the result to the caller.
        if (!ReadFile(file_.get(), destination.data(), static_cast<DWORD>(destination.size()),
                      nullptr, request)) {
            const auto code = GetLastError();
            if (code != ERROR_IO_PENDING) {
                if (code != ERROR_HANDLE_EOF) {
                    request->completion.error = native_error(code);
                }
                if (!PostQueuedCompletionStatus(port_.get(), 0, immediate_key, request)) {
                    const auto error = native_error(GetLastError());
                    pool_.release(request);
                    throw std::system_error(error, "PostQueuedCompletionStatus");
                }
            }
        }
        return {SubmitStatus::Accepted, token};
    }

    std::optional<IoCompletion> reap(Timeout timeout) override {
        return dequeue(static_cast<DWORD>(timeout.count()));
    }

private:
    std::optional<IoCompletion> dequeue(DWORD timeout) {
        OVERLAPPED_ENTRY entry{};
        ULONG count = 0;
        if (!GetQueuedCompletionStatusEx(port_.get(), &entry, 1, &count, timeout, FALSE)) {
            const auto code = GetLastError();
            if (code == WAIT_TIMEOUT) {
                return std::nullopt;
            }
            throw std::system_error(native_error(code), "GetQueuedCompletionStatusEx");
        }

        auto* request = static_cast<Request*>(entry.lpOverlapped);
        auto result = request->completion;
        if (entry.lpCompletionKey != immediate_key) {
            // A successful dequeue can contain a failed operation. Translate
            // its status through the file API without waiting a second time.
            DWORD bytes = 0;
            if (GetOverlappedResult(file_.get(), request, &bytes, FALSE)) {
                result.bytes = bytes;
            } else {
                const auto code = GetLastError();
                if (code != ERROR_HANDLE_EOF) {
                    result.error = native_error(code);
                }
            }
        }
        pool_.release(request);
        return result;
    }

    static constexpr ULONG_PTR immediate_key = 1;
    SlotPool<Request> pool_;
    Handle file_;
    Handle port_;
};

} // namespace

FileLanes open_file(const std::filesystem::path& path, QueueDepths depths) {
    constexpr DWORD sharing = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    Handle foreground(CreateFileW(path.c_str(), GENERIC_READ, sharing, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_OVERLAPPED, nullptr), "CreateFileW");
    // A duplicated handle would still refer to the first port's file object.
    Handle background(ReOpenFile(foreground.get(), GENERIC_READ, sharing, FILE_FLAG_OVERLAPPED),
                      "ReOpenFile");
    return {
        std::make_unique<IocpLane>(Lane::Foreground, depths.foreground, std::move(foreground)),
        std::make_unique<IocpLane>(Lane::Background, depths.background, std::move(background))
    };
}

} // namespace split_reap::detail

#endif
