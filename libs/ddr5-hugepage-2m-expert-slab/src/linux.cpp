// SPDX-License-Identifier: MIT
#include <ddr5/expert_slab.hpp>

#include "platform.hpp"

#include <bit>
#include <cerrno>
#include <new>
#include <system_error>

#include <sys/mman.h>
#include <unistd.h>

namespace ddr5 {
namespace {

// MAP_HUGE_SHIFT selects log2(page size). Avoid the host's default hugetlb
// size, which may be 1 GiB and would invalidate our ceiling calculation.
constexpr int huge_2m = std::bit_cast<int>(
    static_cast<unsigned>(std::countr_zero(huge_page_bytes)) << MAP_HUGE_SHIFT);

void* map_pages(std::size_t bytes, int flags = 0) noexcept {
    void* result = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | flags, -1, 0);
    if (result == nullptr) {
        // A mapping at address zero cannot be exposed as an allocated slot.
        ::munmap(result, bytes);
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return result;
}

} // namespace

std::size_t detail::base_page_size() {
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || !std::has_single_bit(static_cast<std::size_t>(page))) {
        throw std::system_error(std::make_error_code(std::errc::not_supported), "native page size");
    }
    return static_cast<std::size_t>(page);
}

expert_slab::mapping::mapping(const slab_layout& layout, page_policy policy)
    : bytes(layout.preferred_bytes) {
    const bool prefer_huge = policy == page_policy::prefer_huge;
    if (prefer_huge && bytes % huge_page_bytes == 0) {
        void* raw = map_pages(bytes, MAP_HUGETLB | huge_2m);
        if (raw != MAP_FAILED) {
            backend = page_backend::explicit_huge;
            data = ::new (raw) std::byte[bytes];
            return;
        }
    }

    // No overmapping to obtain alignment, even temporarily.
    void* raw = map_pages(bytes);
    if (raw == MAP_FAILED && bytes > layout.minimum_bytes) {
        bytes = layout.minimum_bytes;
        raw = map_pages(bytes);
    }
    if (raw == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "mmap");
    }
    if (prefer_huge && bytes >= huge_page_bytes &&
        ::madvise(raw, bytes, MADV_HUGEPAGE) == 0) {
        backend = page_backend::transparent_hint;
    } else {
        // Also suppress automatic THP promotion on hosts configured "always".
        ::madvise(raw, bytes, MADV_NOHUGEPAGE);
    }
    data = ::new (raw) std::byte[bytes];
}

expert_slab::mapping::~mapping() {
    ::munmap(data, bytes);
}

} // namespace ddr5
