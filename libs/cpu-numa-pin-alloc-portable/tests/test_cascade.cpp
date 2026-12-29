#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#include <sys/mman.h>

// Link-time substitutions affect this test executable only. Use real anonymous
// memory for the payload even when simulating an available huge page pool.
namespace test {
enum class Path { Huge, DenyHugeLock, DenyHuge, DenyAllLocks, DenyTrim, Heap };
struct Trace {
    Path path{};
    unsigned huge_attempts = 0;
    unsigned ordinary_attempts = 0;
    unsigned lock_attempts = 0;
    unsigned successful_unlocks = 0;
    std::size_t live_bytes = 0;
    const void* locked = nullptr;
};
Trace trace;
} // namespace test

extern "C" void* __real_mmap(void*, std::size_t, int, int, int, off_t);
extern "C" int __real_munmap(void*, std::size_t);

extern "C" void* __wrap_mmap(void* address, std::size_t bytes, int protection,
                              int flags, int fd, off_t offset) {
    using test::Path;
    auto& trace = test::trace;
    if ((flags & MAP_HUGETLB) == 0) {
        ++trace.ordinary_attempts;
        if (trace.path == Path::Heap) {
            return MAP_FAILED;
        }
        void* p = ::__real_mmap(address, bytes, protection, flags, fd, offset);
        CHECK(p != MAP_FAILED);
        trace.live_bytes += bytes;
        return p;
    }
    ++trace.huge_attempts;
    CHECK((static_cast<unsigned>(flags) >> MAP_HUGE_SHIFT) == 21u);
    if (trace.path == Path::DenyHuge || trace.path == Path::DenyTrim || trace.path == Path::Heap) {
        return MAP_FAILED;
    }
    constexpr auto huge = numa_alloc::PortableAlignedBuffer::large_page_size;
    CHECK(bytes % huge == 0);
    void* base = ::__real_mmap(nullptr, bytes + huge, protection, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(base != MAP_FAILED);
    const auto prefix = huge - reinterpret_cast<std::uintptr_t>(base) % huge;
    auto* p = static_cast<std::byte*>(base) + prefix;
    CHECK(::__real_munmap(base, prefix) == 0);
    if (prefix != huge) {
        CHECK(::__real_munmap(p + bytes, huge - prefix) == 0);
    }
    trace.live_bytes += bytes;
    return p;
}

extern "C" int __wrap_munmap(void* address, std::size_t bytes) {
    CHECK(test::trace.locked == nullptr);
    CHECK(test::trace.live_bytes >= bytes);
    if (test::trace.path == test::Path::DenyTrim &&
        bytes < 2 * numa_alloc::PortableAlignedBuffer::large_page_size) {
        return -1;
    }
    CHECK(::__real_munmap(address, bytes) == 0);
    test::trace.live_bytes -= bytes;
    return 0;
}

extern "C" int __wrap_mlock(const void* data, std::size_t) {
    auto& trace = test::trace;
    ++trace.lock_attempts;
    if (trace.path == test::Path::DenyAllLocks ||
        (trace.path == test::Path::DenyHugeLock && trace.lock_attempts == 1)) {
        return -1;
    }
    CHECK(trace.locked == nullptr);
    trace.locked = data;
    return 0;
}

extern "C" int __wrap_munlock(const void* data, std::size_t) {
    if (test::trace.locked) {
        CHECK(test::trace.locked == data);
        ++test::trace.successful_unlocks;
        test::trace.locked = nullptr;
    }
    return 0;
}

int main() {
    using numa_alloc::FallbackReason;
    using numa_alloc::PortableAlignedBuffer;
    using test::Path;
    struct Scenario {
        Path path;
        FallbackReason reasons;
        unsigned lock_attempts;
    };
    constexpr Scenario scenarios[] = {
        {Path::Huge, FallbackReason::None, 1},
        {Path::DenyHugeLock, FallbackReason::LargePageLockFailed, 2},
        {Path::DenyHuge, FallbackReason::LargePagesUnavailable, 1},
        {Path::DenyAllLocks, FallbackReason::LargePageLockFailed | FallbackReason::LockFailed, 2},
        {Path::DenyTrim, FallbackReason::LargePagesUnavailable, 1},
        {Path::Heap, FallbackReason::LargePagesUnavailable | FallbackReason::MappingFailed, 1}
    };
    for (const auto scenario : scenarios) {
        test::trace = {scenario.path};
        const bool huge = scenario.path == Path::Huge;
        const bool locked = scenario.path != Path::DenyAllLocks;
        {
            constexpr auto alignment = 2 * PortableAlignedBuffer::large_page_size;
            PortableAlignedBuffer buffer(alignment + 1,
                {.PreferLargePages = true, .LockInRam = true, .Alignment = alignment});
            CHECK(buffer.actual_alignment() >= alignment);
            CHECK(buffer.is_large_page() == huge && buffer.is_locked() == locked);
            CHECK(buffer.fallback_reason() == scenario.reasons);
            CHECK(test::trace.huge_attempts == 1);
            CHECK(test::trace.ordinary_attempts == (huge ? 0u : 1u));
            CHECK(test::trace.lock_attempts == scenario.lock_attempts);
            CHECK(buffer.bytes().back() == std::byte{0});
            buffer.bytes().back() = std::byte{27};
            buffer.prefault_pages();
            CHECK(buffer.bytes().back() == std::byte{27});
        }
        CHECK(test::trace.locked == nullptr);
        CHECK(test::trace.successful_unlocks == (locked ? 1u : 0u));
        CHECK(test::trace.live_bytes == 0);
    }
}
