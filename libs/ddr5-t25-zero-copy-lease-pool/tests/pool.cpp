// SPDX-License-Identifier: MIT
#include "check.hpp"
#include <t25/lease_pool.hpp>

#include <array>
#include <bit>
#include <limits>
#include <string_view>
#include <type_traits>

namespace {

using pool = t25::lease_pool<std::uint32_t>;
using lease = pool::lease;
constexpr auto max_epoch = std::numeric_limits<std::uint64_t>::max();
static_assert(t25::detail::next_generation(max_epoch - 1) == max_epoch);
static_assert(t25::detail::next_generation(max_epoch) == 0);
static_assert(!std::is_copy_constructible_v<lease> && !std::is_copy_assignable_v<lease>);
static_assert(std::is_nothrow_move_constructible_v<lease> && std::is_nothrow_move_assignable_v<lease>);
static_assert(!std::is_move_constructible_v<pool>);
static_assert(std::is_same_v<decltype(std::declval<lease&>().view()), std::span<const std::uint32_t>>);
template<class L>
concept temporary_view = requires { L{}.view(); };
static_assert(!temporary_view<lease>);

void zero_copy() {
    struct weight {
        weight() = default;
        weight(const weight&) = delete;
        weight& operator=(const weight&) = delete;
        float value = 0;
    };
    t25::lease_pool<weight> table(3);
    CHECK(table.capacity() == 3);
    auto data = std::make_unique<weight[]>(257);
    constexpr auto scale = std::bit_cast<float>(std::uint32_t{0x3f000000});
    for (int i = 0; i < 257; ++i) {
        data[i].value = static_cast<float>(i) * scale;
    }
    const auto* address = data.get();
    const auto id = table.publish(2, std::move(data), 257);
    CHECK(id && !data && id.index() == 2 && id.generation() == 1);
    CHECK(!table.try_acquire(0) && !table.try_acquire(1));
    auto a = table.try_acquire(id);
    auto b = table.try_acquire(2);
    CHECK(a && b && a.stamp() == id && b.stamp() == id);
    CHECK(a.view().data() == address && b.view().data() == address);
    CHECK(a.view().size() == 257);
    float sum = 0;
    for (const auto& w : b.view()) {
        sum += w.value;
    }
    CHECK(sum == 16448.0f);
}

void invalid() {
    pool empty(0);
    pool table(1);
    auto data = std::make_unique<std::uint32_t[]>(1);
    auto* raw = data.get();
    auto huge = std::numeric_limits<std::size_t>::max();
    CHECK(!empty.capacity() && !empty.try_acquire(0));
    CHECK(!empty.publish(0, std::move(data), 1));
    CHECK(!table.publish(1, std::move(data), 1));
    CHECK(!table.publish(0, std::move(data), 0));
    CHECK(!table.publish(0, std::move(data), huge));
    CHECK(!table.publish(0, nullptr, 1));
    CHECK(!table.try_acquire(huge));
    pool::ticket none;
    CHECK(!none && !none.generation());
    CHECK(!table.try_acquire(none) && !table.evict(none));
    CHECK(!table.replace(none, std::move(data), 1));
    CHECK(data.get() == raw);
    auto missing = table.try_acquire(0);
    CHECK(!missing && missing.view().empty() && !missing.stamp());
    missing.reset();
    const auto id = table.publish(0, std::move(data), 1);
    CHECK(!table.replace(id, nullptr, 1));
    CHECK(table.try_acquire(id));
}

void stale() {
    pool table(1);
    pool foreign(1);
    const auto a = table.publish(0, std::make_unique<std::uint32_t[]>(1), 1);
    const auto b = foreign.publish(0, std::make_unique<std::uint32_t[]>(1), 1);
    CHECK(a != b && a.generation() == b.generation());
    auto data = std::make_unique<std::uint32_t[]>(9);
    CHECK(!table.try_acquire(b) && !table.evict(b));
    CHECK(!table.replace(b, std::move(data), 9));
    CHECK(table.evict(a) && !table.evict(a));
    CHECK(!table.try_acquire(a) && !table.try_acquire(0));
    CHECK(!table.replace(a, std::move(data), 9));
    CHECK(data);
    auto current = table.publish(0, std::move(data), 9);
    CHECK(current.generation() == 2);
    for (unsigned i = 0; i < 2048; ++i) {
        const auto old = current;
        current = table.replace(old, std::make_unique<std::uint32_t[]>(1), 1);
        CHECK(current && current.generation() == old.generation() + 1);
        auto pinned = table.try_acquire(current);
        CHECK(pinned && !table.try_acquire(old) && !table.try_acquire(a));
        auto spare = std::make_unique<std::uint32_t[]>(1);
        CHECK(!table.evict(old) && !table.replace(old, std::move(spare), 1));
        CHECK(spare);
    }
}

void address_reuse() {
    // Model a slab allocator returning the same physical slot for a new expert.
    struct recycle {
        int** free_slot = nullptr;
        void operator()(int* data) const noexcept { *free_slot = data; }
    };
    using slab_pool = t25::lease_pool<int, recycle>;
    int resident[2] = {7, 11};
    int* available = resident;
    auto claim = [&] {
        return slab_pool::buffer_type(std::exchange(available, nullptr), recycle{&available});
    };
    slab_pool table(1);
    const auto first = table.publish(0, claim(), 2);
    CHECK(first && !available);
    CHECK(table.evict(first) && available == resident);
    available[0] = 13;
    const auto second = table.publish(0, claim(), 2);
    CHECK(second && !available && second.generation() != first.generation());
    CHECK(!table.try_acquire(first) && !table.evict(first));
    auto held = table.try_acquire(second);
    CHECK(held && held.view().data() == resident && held.view()[0] == 13);
    held.reset();
    CHECK(table.evict(second) && available == resident);
}

void moves() {
    pool table(2);
    const auto a = table.publish(0, std::make_unique<std::uint32_t[]>(1), 1);
    const auto b = table.publish(1, std::make_unique<std::uint32_t[]>(1), 1);
    auto first = table.try_acquire(a);
    auto second = table.try_acquire(b);
    lease third(std::move(first));
    CHECK(!first && !first.stamp() && first.view().empty());
    CHECK(third && third.stamp() == a);
    second = std::move(third);
    CHECK(!third && second.stamp() == a);
    CHECK(table.evict(b));
    auto& alias = second;
    second = std::move(alias);
    CHECK(second.stamp() == a);
    first = std::move(second);
    first.reset();
    first.reset();
    CHECK(!first && !second && table.evict(a));
}

void saturation() {
    pool table(1);
    auto old = table.publish(0, std::make_unique<std::uint32_t[]>(1), 1);
    auto id = table.publish(0, std::make_unique<std::uint32_t[]>(1), 1);
    std::array<lease, pool::readers_per_slot> held;
    for (auto& l : held) {
        l = table.try_acquire(id);
        CHECK(l);
    }
    CHECK(!table.try_acquire(0) && !table.try_acquire(id));
    for (std::size_t i = held.size(); i-- > 0;) {
        held[i].reset();
        CHECK(!table.try_acquire(old));
        held[i] = table.try_acquire(0);
        CHECK(held[i] && !table.try_acquire(id));
    }
    for (auto& l : held) {
        l = {};
    }
    CHECK(table.evict(id));
}

void reclamation() {
    struct counter {
        int* count = nullptr;
        void operator()(int* p) const noexcept {
            ++*count;
            delete[] p;
        }
    };
    using counted = t25::lease_pool<int, counter>;
    int retired = 0;
    auto make_buffer = [&] { return counted::buffer_type(new int[2], counter{&retired}); };
    {
        counted table(1);
        const auto a = table.publish(0, make_buffer(), 2);
        CHECK(a && retired == 0);
        const auto b = table.replace(a, make_buffer(), 2);
        CHECK(b && retired == 1);
        CHECK(table.evict(b) && retired == 2);
        CHECK(table.publish(0, make_buffer(), 2) && retired == 2);
    }
    CHECK(retired == 3);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name(argv[1]);
    if (name == "zero_copy") zero_copy();
    else if (name == "invalid") invalid();
    else if (name == "stale") stale();
    else if (name == "address_reuse") address_reuse();
    else if (name == "move") moves();
    else if (name == "saturation") saturation();
    else if (name == "reclamation") reclamation();
    else CHECK(false);
}
