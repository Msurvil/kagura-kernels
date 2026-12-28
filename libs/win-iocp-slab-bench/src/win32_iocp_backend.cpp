// SPDX-License-Identifier: MIT
#ifdef _WIN32
#include "engine.hpp"

#include <windows.h>

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <type_traits>

namespace slab_io::detail {
namespace {

[[noreturn]] void fail(const char* operation, DWORD code = ::GetLastError()) {
    throw std::system_error(static_cast<int>(code), std::system_category(), operation);
}

struct Handle {
    Handle(HANDLE value, const char* operation) : raw(value) {
        if (!raw || raw == INVALID_HANDLE_VALUE) fail(operation);
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { ::CloseHandle(raw); }
    HANDLE raw;
};

std::size_t query_alignment(HANDLE file, const std::filesystem::path& path) {
    std::size_t alignment = sector_size;
    const auto include = [&](DWORD bytes) {
        if (!bytes) return;
        if (!std::has_single_bit(bytes))
            throw std::invalid_argument("invalid device sector size");
        alignment = std::max(alignment, static_cast<std::size_t>(bytes));
    };
    FILE_STORAGE_INFO storage{};
    if (::GetFileInformationByHandleEx(file, FileStorageInfo, &storage, sizeof(storage)) &&
        storage.LogicalBytesPerSector) {
        include(storage.LogicalBytesPerSector);
        include(storage.PhysicalBytesPerSectorForAtomicity);
        include(storage.PhysicalBytesPerSectorForPerformance);
        include(storage.FileSystemEffectivePhysicalBytesPerSectorForAtomicity);
    } else {
        // Some file systems report only the volume's logical sector size.
        const auto absolute = std::filesystem::absolute(path);
        std::array<wchar_t, 32768> root{};
        if (!::GetVolumePathNameW(absolute.c_str(), root.data(), static_cast<DWORD>(root.size())))
            fail("GetVolumePathNameW");
        DWORD sectors{}, bytes{}, available{}, total{};
        if (!::GetDiskFreeSpaceW(root.data(), &sectors, &bytes, &available, &total))
            fail("GetDiskFreeSpaceW");
        include(bytes);
    }
    return alignment;
}

// A private manual-reset event allows draining even if the completion port
// fails. Its low bit is clear, so it does not suppress completion packets.
struct Slot {
    OVERLAPPED ov{};
    Handle event{::CreateEventW(nullptr, TRUE, FALSE, nullptr), "CreateEventW"};
    Task* task{};
};
static_assert(std::is_standard_layout_v<Slot> && offsetof(Slot, ov) == 0);

class IocpEngine final : public Engine {
public:
    IocpEngine(const std::filesystem::path& path, const ReaderOptions& options)
        : slots_(options.queue_depth), free_(options.queue_depth),
          waiting_(task_capacity(options)), done_(task_capacity(options)),
          file_(::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS |
                                  (options.direct_io ? FILE_FLAG_NO_BUFFERING : 0U),
                              nullptr), "CreateFileW"),
          alignment_(query_alignment(file_.raw, path)),
          port_(::CreateIoCompletionPort(file_.raw, nullptr, 0, 1), "CreateIoCompletionPort"),
          skip_success_(options.skip_completion_on_success &&
                        ::SetFileCompletionNotificationModes(
                            file_.raw, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS) != FALSE) {
        for (auto& slot : slots_) free_.push(&slot);
    }

    ~IocpEngine() override {
        // Discard waiting tasks. CancelIoEx can race with success and does
        // not wait for completion, even when cancellation was requested.
        if (!active_) return;
        ::CancelIoEx(file_.raw, nullptr);
        while (active_) {
            if (collect(INFINITE) == ERROR_SUCCESS) continue;
            for (auto& slot : slots_) {
                if (!slot.task) continue;
                DWORD bytes{};
                ::GetOverlappedResult(file_.raw, &slot.ov, &bytes, TRUE);
            }
            break;
        }
    }

    Backend kind() const noexcept override { return Backend::iocp; }
    std::size_t alignment() const noexcept override { return alignment_; }

    void submit(std::span<Task* const> tasks) override {
        for (auto* task : tasks) waiting_.push(task);
        dispatch();
    }

    Task* reap(bool wait) override {
        if (auto* task = done_.pop()) return task;
        assert(active_);
        const auto status = collect(wait ? INFINITE : 0);
        if (status == WAIT_TIMEOUT && !wait) return nullptr;
        if (status != ERROR_SUCCESS) fail("GetQueuedCompletionStatusEx", status);
        dispatch();
        return done_.pop();
    }

private:
    void finish(Slot& slot, DWORD error = ERROR_SUCCESS) noexcept {
        DWORD bytes{};
        // GQCSEx reports success for a batch containing failed operations.
        // Translate each completed status separately, including inline reads.
        if (!error && !::GetOverlappedResult(file_.raw, &slot.ov, &bytes, FALSE))
            error = ::GetLastError();
        if (error == ERROR_SUCCESS) slot.task->transferred = bytes;
        else if (error != ERROR_HANDLE_EOF)
            slot.task->error = {static_cast<int>(error), std::system_category()};
        done_.push(slot.task);
        slot.task = nullptr;
        free_.push(&slot);
    }

    void dispatch() noexcept {
        while (waiting_.size() && free_.size()) {
            auto& slot = *free_.pop();
            auto* task = slot.task = waiting_.pop();
            slot.ov = {};
            slot.ov.Offset = static_cast<DWORD>(task->offset);
            slot.ov.OffsetHigh = static_cast<DWORD>(task->offset >> 32);
            slot.ov.hEvent = slot.event.raw;
            if (::ReadFile(file_.raw, task->buffer, static_cast<DWORD>(task->padded),
                           nullptr, &slot.ov)) {
                // Without the skip mode, TRUE still promises a packet. Never
                // recycle this OVERLAPPED while that packet may be in flight.
                if (skip_success_) {
                    finish(slot);
                    continue;
                }
            } else {
                const auto error = ::GetLastError();
                if (error != ERROR_IO_PENDING) {
                    finish(slot, error);
                    continue;
                }
            }
            ++active_;
        }
    }

    DWORD collect(DWORD timeout) noexcept {
        ULONG count{};
        if (!::GetQueuedCompletionStatusEx(port_.raw, entries_.data(),
                                           static_cast<ULONG>(entries_.size()), &count,
                                           timeout, FALSE))
            return ::GetLastError();
        for (ULONG i = 0; i < count; ++i) {
            auto& slot = *reinterpret_cast<Slot*>(entries_[i].lpOverlapped);
            assert(active_ && slot.task);
            --active_;
            finish(slot);
        }
        return ERROR_SUCCESS;
    }

    std::vector<Slot> slots_;
    Queue<Slot> free_;
    Queue<Task> waiting_, done_;
    Handle file_;
    const std::size_t alignment_;
    Handle port_;
    const bool skip_success_;
    std::size_t active_{};
    std::array<OVERLAPPED_ENTRY, max_queue_depth> entries_{};
};

} // namespace

std::unique_ptr<Engine> make_iocp(const std::filesystem::path& path, const ReaderOptions& options) {
    if (options.backend != Backend::automatic && options.backend != Backend::iocp)
        throw std::invalid_argument("invalid Windows file backend");
    return std::make_unique<IocpEngine>(path, options);
}

} // namespace slab_io::detail
#endif
