#include "detail.hpp"

#ifdef _WIN32
#include <system_error>
#include <type_traits>

namespace cancel_gen {
namespace {

[[noreturn]] void fail(DWORD error, const char* operation) {
    throw std::system_error(static_cast<int>(error), std::system_category(), operation);
}

} // namespace

void Prefetcher::Impl::open(const std::filesystem::path& file) {
    file_handle = CreateFileW(file.c_str(), GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                              nullptr);
    if (file_handle == INVALID_HANDLE_VALUE) fail(GetLastError(), "CreateFileW");
    port = CreateIoCompletionPort(file_handle, nullptr, 0, 1);
    if (!port) fail(GetLastError(), "CreateIoCompletionPort");
    manual = false;
    dispatcher = std::thread(&Impl::run, this);
}

Prefetcher::Impl::~Impl() {
    if (dispatcher.joinable()) {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        wake();
        dispatcher.join();
    }
    if (file_handle != INVALID_HANDLE_VALUE) CloseHandle(file_handle);
    if (port) CloseHandle(port);
}

void Prefetcher::Impl::wake() noexcept {
    if (pending.exchange(1, std::memory_order_release) == 0) {
        if (!PostQueuedCompletionStatus(port, 0, 0, nullptr))
            pending.store(0, std::memory_order_release);
    }
}

void Prefetcher::Impl::cancel_native(Slot& slot) noexcept {
    if (!CancelIoEx(file_handle, &slot.overlapped)) {
        // ERROR_NOT_FOUND can mean the completion packet is already queued.
        // Even unexpected errors leave the slot owned by the completion port.
        if (GetLastError() == ERROR_NOT_FOUND) ++stats.cancel_not_found;
        else ++stats.cancel_errors;
    }
}

void Prefetcher::Impl::issue(Slot& slot) {
    auto& ov = slot.overlapped;
    ov = {};
    const auto& request = slot.result.request;
    ov.Offset = static_cast<DWORD>(request.offset);
    ov.OffsetHigh = static_cast<DWORD>(request.offset >> 32);
    // The handle never enables completion suppression. Synchronous success
    // posts a packet too. Only a definitive issue failure is completed here.
    if (ReadFile(file_handle, slot.buffer, request.bytes, nullptr, &ov)) return;
    const DWORD error = GetLastError();
    if (error == ERROR_IO_PENDING) return;
    std::lock_guard lock(mutex);
    post(slot, 0, error == ERROR_HANDLE_EOF ? 0 : error, error == ERROR_OPERATION_ABORTED);
    drain(1);
}

void Prefetcher::Impl::run() {
    static_assert(std::is_standard_layout_v<Slot> && offsetof(Slot, overlapped) == 0);
    for (;;) {
        DWORD bytes{};
        ULONG_PTR key{};
        OVERLAPPED* packet{};
        // The timeout also allows recovery if posting a control packet fails.
        const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &packet, 100);
        const DWORD error = ok ? ERROR_SUCCESS : GetLastError();
        if (!packet && ok) pending.exchange(0, std::memory_order_acquire);

        std::unique_lock lock(mutex);
        if (packet) {
            auto* slot = reinterpret_cast<Slot*>(packet);
            post(*slot, bytes, error == ERROR_HANDLE_EOF ? 0 : error,
                 error == ERROR_OPERATION_ABORTED);
            drain(1);
        }

        // One dispatcher owns both submission and cancellation. It rechecks
        // the epoch after each ReadFile, before issuing any further reads.
        for (;;) {
            sweep();
            if (stopping && !quarantine.head && !active.head) return;
            Slot* slot = start();
            if (!slot) break;
            lock.unlock();
            issue(*slot);
            lock.lock();
        }
    }
}

} // namespace cancel_gen
#endif
