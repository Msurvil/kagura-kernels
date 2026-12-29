#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#include <windows.h>
#else
#include <cerrno>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/sysinfo.h>
#endif
#endif

#include "wsf/flusher.hpp"

#include <bit>
#include <limits>
#include <stdexcept>

namespace wsf {

std::size_t page_size() {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const auto bytes = info.dwPageSize;
#else
    const auto bytes = ::sysconf(_SC_PAGESIZE);
#endif
    if (bytes > 0) {
        return static_cast<std::size_t>(bytes);
    }
    throw std::runtime_error("could not determine page size");
}

std::optional<std::uint64_t> host_free_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX info{};
    info.dwLength = sizeof(info);
    if (!GlobalMemoryStatusEx(&info)) {
        return std::nullopt;
    }
    return info.ullAvailPhys;
#else
#ifdef __linux__
    struct sysinfo info{};
    if (::sysinfo(&info) != 0) {
        return std::nullopt;
    }
    const std::uint64_t units = info.freeram;
    const std::uint64_t scale = info.mem_unit;
#elif defined(_SC_AVPHYS_PAGES)
    const auto pages = ::sysconf(_SC_AVPHYS_PAGES);
    const auto bytes = ::sysconf(_SC_PAGESIZE);
    if (pages < 0 || bytes <= 0) {
        return std::nullopt;
    }
    const auto units = static_cast<std::uint64_t>(pages);
    const auto scale = static_cast<std::uint64_t>(bytes);
#else
    return std::nullopt;
#endif
#if defined(__linux__) || defined(_SC_AVPHYS_PAGES)
    if (scale == 0 || units > std::numeric_limits<std::uint64_t>::max() / scale) {
        return std::nullopt;
    }
    return units * scale;
#endif
#endif
}

namespace {

#ifdef _WIN32
template<class Function>
Function resolve(HMODULE module, const char* name) noexcept {
    return module ? std::bit_cast<Function>(GetProcAddress(module, name)) : nullptr;
}

struct WindowsApi {
    using Flush = BOOL (WINAPI*)(LPCVOID, SIZE_T);
    using Discard = DWORD (WINAPI*)(PVOID, SIZE_T);
    using Prefetch = BOOL (WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);

    HMODULE module = GetModuleHandleW(L"kernel32.dll");
    Flush flush = resolve<Flush>(module, "FlushViewOfFile");
    Discard discard = resolve<Discard>(module, "DiscardVirtualMemory");
    Prefetch prefetch = resolve<Prefetch>(module, "PrefetchVirtualMemory");
};

Result system_error(DWORD code) noexcept {
    return {Status::SystemError, static_cast<std::uint32_t>(code)};
}

Result execute(void* context, Operation operation, RegionInfo region) noexcept {
    const auto& api = *static_cast<const WindowsApi*>(context);
    if (operation == Operation::DiscardScratch) {
        if (region.kind != RegionClass::ScratchArena) {
            return {Status::Rejected};
        }
        if (!api.discard) {
            return {Status::Unsupported};
        }
        MEMORY_BASIC_INFORMATION info{};
        if (!VirtualQuery(region.base, &info, sizeof(info))) {
            return system_error(GetLastError());
        }
        if (info.Type != MEM_PRIVATE || info.State != MEM_COMMIT ||
            info.Protect != PAGE_READWRITE || info.RegionSize < region.bytes) {
            return {Status::Rejected};
        }
        const auto error = api.discard(region.base, region.bytes);
        return error == ERROR_SUCCESS ? Result{} : system_error(error);
    }
    if (region.kind != RegionClass::ColdMappedFile) {
        return {Status::Rejected};
    }
    if (operation == Operation::PrefetchFile) {
        if (!api.prefetch) {
            return {Status::Unsupported};
        }
        WIN32_MEMORY_RANGE_ENTRY range{region.base, region.bytes};
        return api.prefetch(GetCurrentProcess(), 1, &range, 0) ? Result{} :
                                                                 system_error(GetLastError());
    }
    // A mapped view is never passed to the private-memory discard API.
    if (!api.flush) {
        return {Status::Unsupported};
    }
    return api.flush(region.base, region.bytes) ? Result{} : system_error(GetLastError());
}
#else
Result system_error() noexcept {
    return {Status::SystemError, static_cast<std::uint32_t>(errno)};
}

Result execute(void*, Operation operation, RegionInfo region) noexcept {
    const auto advise = [region](int advice) noexcept -> Result {
        return ::madvise(region.base, region.bytes, advice) == 0 ? Result{} : system_error();
    };
    if (operation == Operation::DiscardScratch) {
        if (region.kind != RegionClass::ScratchArena) {
            return {Status::Rejected};
        }
        return advise(MADV_DONTNEED);
    }
    if (region.kind != RegionClass::ColdMappedFile) {
        return {Status::Rejected};
    }
    if (operation == Operation::PrefetchFile) {
        return advise(MADV_WILLNEED);
    }
    if (::msync(region.base, region.bytes, MS_SYNC) != 0) {
        return system_error();
    }
    if (operation == Operation::ReleaseFile) {
        return advise(MADV_DONTNEED);
    }
#ifdef MADV_COLD
    return advise(MADV_COLD);
#else
    return {Status::Unsupported};
#endif
}
#endif

} // namespace

Backend TargetedFlusher::native_backend() noexcept {
#ifdef _WIN32
    static WindowsApi api;
    return {&api, execute};
#else
    return {nullptr, execute};
#endif
}

} // namespace wsf
