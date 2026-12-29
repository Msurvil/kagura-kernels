// SPDX-License-Identifier: MIT
#include "internal.hpp"

#ifdef _WIN32
#include <exception>

namespace dual_lane::detail {
namespace {

std::error_code read_error(DWORD code) noexcept {
    if (code == ERROR_SUCCESS || code == ERROR_HANDLE_EOF) {
        return {};
    }
    if (code == ERROR_OPERATION_ABORTED) {
        return std::make_error_code(std::errc::operation_canceled);
    }
    return {static_cast<int>(code), std::system_category()};
}

} // namespace

NativeFile::NativeFile(const std::filesystem::path& path, Lane lane, std::size_t workers)
    : file_(CreateFileW(path.c_str(), GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr)) {
    if (file_ == INVALID_HANDLE_VALUE) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "CreateFileW");
    }
    // Hints are advisory and may be unsupported by the underlying filesystem.
    FILE_IO_PRIORITY_HINT_INFO hint{lane == Lane::Background ? IoPriorityHintLow
                                                            : IoPriorityHintNormal};
    SetFileInformationByHandle(file_, FileIoPriorityHintInfo, &hint, sizeof(hint));
    port_ = CreateIoCompletionPort(file_, nullptr, 0, static_cast<DWORD>(workers));
    if (!port_) {
        const auto code = GetLastError();
        CloseHandle(file_);
        throw std::system_error(static_cast<int>(code), std::system_category(),
                                "CreateIoCompletionPort");
    }
}

NativeFile::~NativeFile() {
    CloseHandle(file_);
    CloseHandle(port_);
}

void NativeFile::cancel(Request& request) const noexcept {
    if (request.issued.load()) {
        // ERROR_NOT_FOUND is normal when the packet is already queued.
        CancelIoEx(file_, &request);
    }
}

Completion NativeFile::read(RequestPtr request) const noexcept {
    if (!ReadFile(file_, request->storage.get(), static_cast<DWORD>(request->size),
                  nullptr, request.get())) {
        const auto code = GetLastError();
        if (code != ERROR_IO_PENDING) {
            return {request.get(), 0, read_error(code)};
        }
    }
    // Both synchronous success and ERROR_IO_PENDING promise one packet.
    // Cover cancellation racing with submission, before issued became true.
    request->issued.store(true);
    request->issued.notify_all();
    if (request->cancelled.load()) {
        cancel(*request);
    }
    request.reset();

    DWORD bytes = 0;
    ULONG_PTR key = 0;
    OVERLAPPED* operation = nullptr;
    const BOOL ok = GetQueuedCompletionStatus(port_, &bytes, &key, &operation, INFINITE);
    const auto code = ok ? ERROR_SUCCESS : GetLastError();
    // Ports stay open until all workers join. No synthetic packets are posted.
    if (!operation) {
        std::terminate();
    }
    auto* done = static_cast<Request*>(operation);
    // A different worker may dequeue the packet before ReadFile returns.
    done->issued.wait(false);
    return {done, bytes, read_error(code)};
}

} // namespace dual_lane::detail
#endif
