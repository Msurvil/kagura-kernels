// SPDX-License-Identifier: MIT
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef NTDDI_VERSION
#define NTDDI_VERSION 0x0A000010 // Windows 11 SDK declarations only. No static IoRing imports.
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#if __has_include(<ioringapi.h>) && defined(NTDDI_WIN10_CO) && NTDDI_VERSION >= NTDDI_WIN10_CO
#include <ioringapi.h>
#define NVME_HAS_IORING 1
#endif

#include "queue.hpp"

#include <atomic>
#include <bit>
#include <system_error>
#include <vector>

namespace nvme::detail {
namespace {

class Handle {
public:
    explicit Handle(HANDLE value) : value_(value) {
        if (!value || value == INVALID_HANDLE_VALUE)
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "creating Windows I/O handle");
    }
    ~Handle() { CloseHandle(value_); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    HANDLE get() const noexcept { return value_; }
private:
    HANDLE value_;
};

Handle open_file(const char* path, bool background) {
    HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (background && file != INVALID_HANDLE_VALUE) {
        FILE_IO_PRIORITY_HINT_INFO hint{IoPriorityHintLow};
        // This hint may be unsupported by a file system or storage driver.
        SetFileInformationByHandle(file, FileIoPriorityHintInfo, &hint, sizeof(hint));
    }
    return Handle(file);
}

class IocpQueue final : public Queue {
public:
    IocpQueue(const char* path, bool background, std::size_t depth)
        : file_(open_file(path, background)),
          port_(CreateIoCompletionPort(file_.get(), nullptr, 0, 1)), operations_(depth) {}

    void wake() noexcept override {
        if (!notified_.exchange(true)) {
            if (!PostQueuedCompletionStatus(port_.get(), 0, 0, nullptr))
                notified_.store(false);
        }
    }

    std::uint32_t read(std::size_t slot, std::byte* data, std::uint32_t bytes,
                       std::uint64_t offset) noexcept override {
        auto& op = operations_[slot];
        op = {};
        op.Offset = static_cast<DWORD>(offset);
        op.OffsetHigh = static_cast<DWORD>(offset >> 32);
        // Synchronous success also queues a packet. Never complete it inline.
        if (ReadFile(file_.get(), data, bytes, nullptr, &op)) return 0;
        const auto error = GetLastError();
        return error == ERROR_IO_PENDING ? 0 : error;
    }

    void cancel(std::size_t slot) noexcept override {
        CancelIoEx(file_.get(), &operations_[slot]);
    }

    Completion wait() noexcept override {
        OVERLAPPED* op = nullptr;
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        const BOOL ok = GetQueuedCompletionStatus(port_.get(), &bytes, &key, &op, 1000);
        const DWORD error = ok ? ERROR_SUCCESS : GetLastError();
        if (!op) {
            notified_.store(false);
            return {};
        }
        return {static_cast<std::size_t>(op - operations_.data()), bytes, error};
    }

private:
    Handle file_;
    Handle port_;
    std::vector<OVERLAPPED> operations_;
    std::atomic<bool> notified_{false};
};

#ifdef NVME_HAS_IORING
struct Unavailable {};

template<class Function>
Function resolve(HMODULE module, const char* name) {
    const auto address = GetProcAddress(module, name);
    if (!address) throw Unavailable{};
    return std::bit_cast<Function>(address);
}

// Use SDK signatures for the ABI but resolve every symbol at runtime.
struct RingApi {
    explicit RingApi(HMODULE module)
        : query(resolve<decltype(&QueryIoRingCapabilities)>(module, "QueryIoRingCapabilities")),
          create(resolve<decltype(&CreateIoRing)>(module, "CreateIoRing")),
          close(resolve<decltype(&CloseIoRing)>(module, "CloseIoRing")),
          supported(resolve<decltype(&IsIoRingOpSupported)>(module, "IsIoRingOpSupported")),
          buffers(resolve<decltype(&BuildIoRingRegisterBuffers)>(module, "BuildIoRingRegisterBuffers")),
          read(resolve<decltype(&BuildIoRingReadFile)>(module, "BuildIoRingReadFile")),
          cancel(resolve<decltype(&BuildIoRingCancelRequest)>(module, "BuildIoRingCancelRequest")),
          submit(resolve<decltype(&SubmitIoRing)>(module, "SubmitIoRing")),
          pop(resolve<decltype(&PopIoRingCompletion)>(module, "PopIoRingCompletion")),
          set_event(std::bit_cast<decltype(&SetIoRingCompletionEvent)>(
              GetProcAddress(module, "SetIoRingCompletionEvent"))) {}

    decltype(&QueryIoRingCapabilities) query;
    decltype(&CreateIoRing) create;
    decltype(&CloseIoRing) close;
    decltype(&IsIoRingOpSupported) supported;
    decltype(&BuildIoRingRegisterBuffers) buffers;
    decltype(&BuildIoRingReadFile) read;
    decltype(&BuildIoRingCancelRequest) cancel;
    decltype(&SubmitIoRing) submit;
    decltype(&PopIoRingCompletion) pop;
    decltype(&SetIoRingCompletionEvent) set_event;
};

struct Ring {
    explicit Ring(HMODULE module) : api(module) {}
    ~Ring() { if (handle) api.close(handle); }
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;
    RingApi api;
    HIORING handle = nullptr;
};

class IoRingQueue final : public Queue {
public:
    IoRingQueue(HMODULE module, const char* path, bool background,
                std::span<std::byte> region, std::size_t depth)
        : file_(open_file(path, background)), event_(CreateEventW(nullptr, FALSE, FALSE, nullptr)),
          ring_(module), base_(region.data()), tokens_(depth) {
        const auto& api = ring_.api;
        IORING_CAPABILITIES caps{};
        const auto size = std::bit_ceil(static_cast<UINT32>(depth));
        if (FAILED(api.query(&caps)) || caps.MaxVersion < IORING_VERSION_1 ||
            caps.MaxSubmissionQueueSize < size || caps.MaxCompletionQueueSize < size * 2 ||
            FAILED(api.create(IORING_VERSION_1, {}, size, size * 2, &ring_.handle)))
            throw Unavailable{};
        const auto h = ring_.handle;
        if (!api.supported(h, IORING_OP_READ) || !api.supported(h, IORING_OP_REGISTER_BUFFERS) ||
            !api.supported(h, IORING_OP_CANCEL))
            throw Unavailable{};

        const IORING_BUFFER_INFO info{base_, static_cast<UINT32>(region.size())};
        IORING_CQE cqe{};
        if (FAILED(api.buffers(h, 1, &info, 0)) ||
            FAILED(api.submit(h, 1, INFINITE, nullptr)) ||
            api.pop(h, &cqe) != S_OK || FAILED(cqe.ResultCode))
            throw Unavailable{};
        has_event_ = api.set_event && SUCCEEDED(api.set_event(h, event_.get()));
    }

    ~IoRingQueue() override {
        // Cancellation acknowledgments can arrive after the matching reads.
        while (cancels_) wait();
    }

    void wake() noexcept override { SetEvent(event_.get()); }

    std::uint32_t read(std::size_t slot, std::byte* data, std::uint32_t bytes,
                       std::uint64_t offset) noexcept override {
        if (FAILED(failure_)) return static_cast<std::uint32_t>(failure_);
        // Low bits encode slot + 1. A late cancel must not target a reused slot.
        const auto token = (++sequence_ << 9) | (slot + 1);
        const auto hr = ring_.api.read(ring_.handle, IoRingHandleRefFromHandle(file_.get()),
                                      IoRingBufferRefFromIndexAndOffset(0, static_cast<UINT32>(data - base_)),
                                      bytes, offset, token, IOSQE_FLAGS_NONE);
        if (FAILED(hr)) return static_cast<std::uint32_t>(hr);
        if (!submit()) return static_cast<std::uint32_t>(failure_);
        tokens_[slot] = token;
        ++reads_;
        return 0;
    }

    void cancel(std::size_t slot) noexcept override {
        if (FAILED(failure_) || cancels_ >= tokens_.size()) return;
        if (SUCCEEDED(ring_.api.cancel(ring_.handle, IoRingHandleRefFromHandle(file_.get()),
                                       tokens_[slot], 0)) && submit())
            ++cancels_;
    }

    Completion wait() noexcept override {
        IORING_CQE cqe{};
        const auto hr = ring_.api.pop(ring_.handle, &cqe);
        if (hr == S_OK) {
            if (cqe.UserData == 0) {
                --cancels_;
                return {};
            }
            --reads_;
            const auto slot = (cqe.UserData & 511u) - 1;
            const auto error = FAILED(cqe.ResultCode) ? static_cast<std::uint32_t>(cqe.ResultCode) : 0u;
            return {slot, static_cast<std::uint32_t>(cqe.Information), error};
        }
        // Completion events signal only an empty -> nonempty transition.
        // Always pop before waiting. Early builds without this export poll
        // only while I/O is outstanding, and sleep on the submit event at idle.
        if (has_event_ || (!reads_ && !cancels_)) WaitForSingleObject(event_.get(), INFINITE);
        else SwitchToThread();
        return {};
    }

private:
    bool submit() noexcept {
        // On failure the SQE remains queued. Poison this ring so that a later
        // submit can never start an operation on a returned buffer.
        failure_ = ring_.api.submit(ring_.handle, 0, 0, nullptr);
        return SUCCEEDED(failure_);
    }

    Handle file_;
    Handle event_;
    Ring ring_;
    std::byte* base_;
    std::vector<UINT_PTR> tokens_;
    UINT_PTR sequence_ = 0;
    std::size_t reads_ = 0;
    std::size_t cancels_ = 0;
    HRESULT failure_ = S_OK;
    bool has_event_ = false;
};
#endif

} // namespace

Queues open_queues(const char* path, std::span<std::byte> demand, std::span<std::byte> prefetch,
                   const Options& options) {
    const auto depth = options.queue_depth;
#ifdef NVME_HAS_IORING
    if (options.backend == Backend::IoRing) {
        if (auto module = GetModuleHandleW(L"kernelbase.dll")) {
            try {
                return {Backend::IoRing,
                        std::make_unique<IoRingQueue>(module, path, false, demand, depth),
                        std::make_unique<IoRingQueue>(module, path, true, prefetch, depth)};
            } catch (const Unavailable&) {
                // Both lanes fall back together, including on registration failure.
            }
        }
    }
#else
    (void)demand;
    (void)prefetch;
#endif
    return {Backend::IOCP, std::make_unique<IocpQueue>(path, false, depth),
            std::make_unique<IocpQueue>(path, true, depth)};
}
} // namespace nvme::detail
