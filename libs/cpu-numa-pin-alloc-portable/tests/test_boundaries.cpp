#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#include <limits>
#include <new>
#include <stdexcept>

int main() {
    using numa_alloc::PortableAlignedBuffer;
    PortableAlignedBuffer empty(0, {.PreferLargePages = true, .LockInRam = true,
                                     .PreferredNumaNode = 0});
    CHECK(empty.empty() && empty.data() == nullptr);
    CHECK(empty.bytes().empty() && empty.actual_alignment() == 0);
    CHECK(!empty.is_large_page() && !empty.is_locked() && !empty.numa_preference_applied());
    CHECK(empty.fallback_reason() == numa_alloc::FallbackReason::None);
    empty.prefault_pages();
    test::expect_throw<std::invalid_argument>([&] { empty.prefault_pages(0); });

    const std::size_t invalid[] = {0, 1, 32, 63, 65, 96, 4095};
    for (const auto alignment : invalid) {
        test::expect_throw<std::invalid_argument>([=] {
            PortableAlignedBuffer buffer(7, {.Alignment = alignment});
        });
    }
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    test::expect_throw<std::bad_array_new_length>([=] {
        PortableAlignedBuffer buffer(maximum, {.PreferLargePages = true});
    });
    test::expect_throw<std::bad_array_new_length>([=] {
        PortableAlignedBuffer buffer(1, {.Alignment = maximum / 2 + 1});
    });
    test::expect_throw<std::bad_alloc>([] {
        const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        PortableAlignedBuffer buffer(limit, {.PreferLargePages = true, .Alignment = 8192});
    });
    PortableAlignedBuffer one(1);
    one.bytes()[0] = std::byte{37};
    one.prefault_pages(maximum);
    CHECK(one.bytes()[0] == std::byte{37});
}
