#include "platform.hpp"

#include <bit>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace numa_alloc {

PortableAlignedBuffer::PortableAlignedBuffer(std::size_t bytes, BufferPolicy policy) {
    if (policy.Alignment < 64 || !std::has_single_bit(policy.Alignment)) {
        throw std::invalid_argument("Alignment must be a power of two of at least 64 bytes");
    }
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (bytes > limit || policy.Alignment > limit) {
        throw std::bad_array_new_length{};
    }
    if (bytes == 0) {
        return;
    }

    auto reasons = FallbackReason::None;
    for (bool large = policy.PreferLargePages; ; large = false) {
        auto region = detail::map_pages(bytes, policy, large);
        if (!region.base) {
            if (large) {
                reasons = reasons | FallbackReason::LargePagesUnavailable;
                continue;
            }
            region = detail::allocate_aligned(bytes, policy.Alignment);
            if (!region.base) {
                throw std::bad_alloc{};
            }
            reasons = reasons | FallbackReason::MappingFailed;
        }

        const bool locked = policy.LockInRam && detail::lock_pages(region.data, bytes);
        if (policy.LockInRam && !locked) {
            if (large) {
                detail::free_region(region.base, region.extent);
                reasons = reasons | FallbackReason::LargePageLockFailed;
                continue;
            }
            // The ordinary mapping is already aligned and can be kept unlocked.
            reasons = reasons | FallbackReason::LockFailed;
        }
        if (policy.PreferredNumaNode && !region.numa) {
            reasons = reasons | FallbackReason::NumaPreferenceFailed;
        }
        state_ = {region.base, region.extent, region.data, bytes, large, locked, region.numa, reasons};
        return;
    }
}

PortableAlignedBuffer::~PortableAlignedBuffer() {
    release();
}

PortableAlignedBuffer::PortableAlignedBuffer(PortableAlignedBuffer&& other) noexcept
    : state_(std::exchange(other.state_, {})) {}

PortableAlignedBuffer& PortableAlignedBuffer::operator=(PortableAlignedBuffer&& other) noexcept {
    if (this != &other) {
        release();
        state_ = std::exchange(other.state_, {});
    }
    return *this;
}

void PortableAlignedBuffer::release() noexcept {
    if (state_.locked) {
        detail::unlock_pages(state_.data, state_.size);
    }
    if (state_.base) {
        detail::free_region(state_.base, state_.extent);
    }
}

std::size_t PortableAlignedBuffer::actual_alignment() const noexcept {
    if (empty()) {
        return 0;
    }
    const auto address = reinterpret_cast<std::uintptr_t>(data());
    return std::size_t{1} << std::countr_zero(address);
}

void PortableAlignedBuffer::prefault_pages() noexcept {
    prefault_pages(system_page_size());
}

void PortableAlignedBuffer::prefault_pages(std::size_t stride) {
    if (stride == 0) {
        throw std::invalid_argument("Prefault stride must be positive");
    }
    if (empty()) {
        return;
    }
    volatile std::byte* const p = data();
    const auto last = size() - 1;
    std::size_t offset = 0;
    for (;;) {
        p[offset] = p[offset];
        if (stride > last - offset) {
            break;
        }
        offset += stride;
    }
    // A non-divisor of the page size can skip the final partial page.
    if (offset != last) {
        p[last] = p[last];
    }
}

} // namespace numa_alloc
