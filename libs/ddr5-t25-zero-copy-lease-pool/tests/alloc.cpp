// SPDX-License-Identifier: MIT
#include "check.hpp"
#include <t25/dot.hpp>
#include <t25/lease_pool.hpp>

#include <array>
#include <new>

std::size_t allocation_count() noexcept;

int main() {
    // A direct call (not an elidable new-expression) checks the counter itself.
    const auto start = allocation_count();
    ::operator delete(::operator new(1));
    ::operator delete[](::operator new[](64, std::align_val_t{64}), std::align_val_t{64});
    CHECK(allocation_count() == start + 2);

    using pool = t25::lease_pool<std::int8_t>;
    pool table(2);
    std::array<std::uint8_t, 64> input{};
    input[0] = 7;
    const auto stale = table.publish(0, std::make_unique<std::int8_t[]>(1), 1);
    auto data = std::make_unique<std::int8_t[]>(input.size());
    data[0] = -9;
    const auto id = table.replace(stale, std::move(data), input.size());
    CHECK(id);
    const auto before = allocation_count();
    std::int64_t checksum = 0;
    for (int i = 0; i < 100'000; ++i) {
        auto first = table.try_acquire(id);
        CHECK(first && !table.try_acquire(stale) && !table.try_acquire(1));
        auto second = table.try_acquire(0);
        CHECK(second && second.stamp() == id);
        first = std::move(second);
        const auto result = t25::dot_u8s8(input, first.view());
        CHECK(result);
        checksum += *result;
    }
    CHECK(checksum == -6'300'000);
    CHECK(allocation_count() == before);
    std::puts("100000 lease/compute iterations, zero calls to global new");
}
