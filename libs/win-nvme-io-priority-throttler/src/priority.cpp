#include <nvme/priority.hpp>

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

#include <bit>
#else
#include <cerrno>
#include <fcntl.h>
#endif

namespace nvme {

HintResult set_file_priority(FileHandle handle, Priority priority) noexcept {
#ifdef _WIN32
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) {
        return HintResult::invalid_handle;
    }

    // Resolve once so an unavailable entry point cannot prevent process startup.
    static const auto set_info = [] {
        const auto module = ::GetModuleHandleW(L"kernel32.dll");
        const auto address = module ? ::GetProcAddress(module, "SetFileInformationByHandle")
                                    : nullptr;
        return std::bit_cast<decltype(&::SetFileInformationByHandle)>(address);
    }();
    if (!set_info) {
        return HintResult::unsupported;
    }

    FILE_IO_PRIORITY_HINT_INFO info{};
    info.PriorityHint = priority == Priority::background ? IoPriorityHintLow : IoPriorityHintNormal;
    if (set_info(handle, FileIoPriorityHintInfo, &info, sizeof(info))) {
        return HintResult::applied;
    }
    switch (::GetLastError()) {
    case ERROR_INVALID_HANDLE:
        return HintResult::invalid_handle;
    case ERROR_INVALID_FUNCTION:
    case ERROR_INVALID_PARAMETER:
    case ERROR_CALL_NOT_IMPLEMENTED:
    case ERROR_NOT_SUPPORTED:
        return HintResult::unsupported;
    default:
        return HintResult::failed;
    }
#else
    (void)priority;
    if (handle < 0 || (::fcntl(handle, F_GETFD) == -1 && errno == EBADF)) {
        return HintResult::invalid_handle;
    }
    return HintResult::unsupported;
#endif
}

} // namespace nvme
