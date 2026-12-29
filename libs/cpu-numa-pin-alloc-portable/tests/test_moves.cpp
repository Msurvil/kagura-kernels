#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#include <type_traits>
#include <utility>

using Buffer = numa_alloc::PortableAlignedBuffer;

static_assert(!std::is_copy_constructible_v<Buffer> && !std::is_copy_assignable_v<Buffer>);
static_assert(std::is_nothrow_move_constructible_v<Buffer>);
static_assert(std::is_nothrow_move_assignable_v<Buffer>);
static_assert(std::is_nothrow_destructible_v<Buffer>);

namespace test {
void check_empty(const Buffer& buffer) {
    CHECK(buffer.data() == nullptr && buffer.empty());
    CHECK(!buffer.is_locked() && !buffer.is_large_page());
    CHECK(buffer.actual_alignment() == 0 && !buffer.numa_preference_applied());
    CHECK(buffer.fallback_reason() == numa_alloc::FallbackReason::None);
}
} // namespace test

int main() {
    Buffer source(32769, {.PreferLargePages = true, .LockInRam = true,
                          .PreferredNumaNode = 0, .Alignment = 8192});
    source.bytes().back() = std::byte{0xab};
    auto* original = source.data();
    const auto reasons = source.fallback_reason();
    const auto alignment = source.actual_alignment();
    const bool locked = source.is_locked();
    const bool large = source.is_large_page();
    const bool numa = source.numa_preference_applied();

    Buffer moved(std::move(source));
    test::check_empty(source);
    source.prefault_pages();
    Buffer destination(8193, {.LockInRam = true});
    destination = std::move(moved);
    test::check_empty(moved);
    auto& alias = destination;
    destination = std::move(alias);
    CHECK(destination.data() == original && destination.size() == 32769);
    CHECK(destination.bytes().back() == std::byte{0xab});
    CHECK(destination.fallback_reason() == reasons);
    CHECK(destination.actual_alignment() == alignment);
    CHECK(destination.is_locked() == locked && destination.is_large_page() == large);
    CHECK(destination.numa_preference_applied() == numa);

    source = std::move(destination);
    test::check_empty(destination);
    CHECK(source.data() == original);
    source = Buffer{};
    test::check_empty(source);
}
