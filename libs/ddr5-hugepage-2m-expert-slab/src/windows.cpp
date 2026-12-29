// SPDX-License-Identifier: MIT
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <ddr5/expert_slab.hpp>

#include "platform.hpp"

#include <exception>
#include <new>
#include <system_error>

namespace ddr5 {
namespace {

void* allocate_large(std::size_t bytes) noexcept {
    return ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                          PAGE_READWRITE);
}

void* try_large(std::size_t bytes) noexcept {
    if (::GetLargePageMinimum() != huge_page_bytes) {
        return nullptr;
    }

    // Preserve an existing impersonation context. It may already have the
    // privilege, but we must not replace it with the process identity.
    HANDLE token = nullptr;
    if (::OpenThreadToken(::GetCurrentThread(), TOKEN_QUERY, TRUE, &token)) {
        ::CloseHandle(token);
        return allocate_large(bytes);
    }
    if (::GetLastError() != ERROR_NO_TOKEN || !::ImpersonateSelf(SecurityImpersonation)) {
        return nullptr;
    }

    // Adjust a temporary thread token, never the shared process token.
    void* result = nullptr;
    if (::OpenThreadToken(::GetCurrentThread(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                          TRUE, &token)) {
        TOKEN_PRIVILEGES privileges{};
        privileges.PrivilegeCount = 1;
        privileges.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        if (::LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege",
                                    &privileges.Privileges[0].Luid) &&
            ::AdjustTokenPrivileges(token, FALSE, &privileges, 0, nullptr, nullptr) &&
            ::GetLastError() == ERROR_SUCCESS) {
            result = allocate_large(bytes);
        }
        ::CloseHandle(token);
    }
    if (!::RevertToSelf()) {
        // Continuing would leave the caller under an unexpected identity.
        std::terminate();
    }
    return result;
}

} // namespace

std::size_t detail::base_page_size() {
    SYSTEM_INFO info{};
    ::GetSystemInfo(&info);
    return info.dwPageSize;
}

expert_slab::mapping::mapping(const slab_layout& layout, page_policy policy)
    : bytes(layout.preferred_bytes) {
    if (policy == page_policy::prefer_huge && bytes % huge_page_bytes == 0) {
        if (void* raw = try_large(bytes)) {
            backend = page_backend::explicit_huge;
            data = ::new (raw) std::byte[bytes];
            return;
        }
    }
    bytes = layout.minimum_bytes;
    void* raw = ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!raw) {
        throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                "VirtualAlloc");
    }
    data = ::new (raw) std::byte[bytes];
}

expert_slab::mapping::~mapping() {
    ::VirtualFree(data, 0, MEM_RELEASE);
}

} // namespace ddr5
