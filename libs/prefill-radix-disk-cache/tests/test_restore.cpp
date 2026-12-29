#include "test_common.hpp"

int main() {
    using namespace prefill;
    test::TempSlab temp;
    RadixPrefixCache cache({2, 8, temp.path, 3});
    const test::Key a{1, 2, 3, 4, 5, 6}, b{1, 2, 3, 4, 9, 10, 11};
    const test::Key query{1, 2, 3, 4, 9, 10, 99};
    std::array<std::byte, 18> payload_a{};
    std::array<std::byte, 21> payload_b{};
    for (unsigned i = 0; i < payload_a.size(); ++i) payload_a[i] = std::byte(200u - i);
    for (unsigned i = 0; i < payload_b.size(); ++i) payload_b[i] = std::byte(40u + i);
    CHECK(cache.insert(a, payload_a) == 6);
    CHECK(cache.insert(b, payload_b) == 7);
    auto pin = cache.pin(Tokens(b).first(3)); // split a contiguous disk run
    pin.reset();
    auto plan = cache.match_and_plan_restore(query);
    CHECK(plan.ram_hit_tokens == 2 && plan.disk_hit_tokens == 4 && plan.miss_tokens == 1);
    CHECK(plan.disk_read_extents == std::vector<DiskExtent>{{0, 6}, {12, 6}});

    std::array<std::byte, 21> expected{};
    std::copy_n(payload_a.begin(), 12, expected.begin());
    std::copy_n(payload_b.begin() + 12, 6, expected.begin() + 12);
    std::array<std::byte, 21> output{};
    CHECK(cache.restore(query, plan, output) == Match{2, 4, 1});
    CHECK(output == expected);

    cache.insert(test::Key{42}, std::span(payload_a).first(3));
    test::throws<std::invalid_argument>([&] { cache.restore(query, plan, output); });
    cache.match_and_plan_restore(query, plan);
    CHECK(plan.ram_hit_tokens == 1 && plan.disk_hit_tokens == 5);
    CHECK(plan.disk_read_extents == std::vector<DiskExtent>{{21, 3}, {0, 6}, {12, 6}});
    std::ifstream file(temp.path, std::ios::binary);
    std::array<std::byte, 15> disk_bytes{};
    std::size_t cursor = 0;
    for (const auto& ext : plan.disk_read_extents) {
        file.seekg(static_cast<std::streamoff>(ext.file_offset));
        file.read(reinterpret_cast<char*>(disk_bytes.data() + cursor),
                  static_cast<std::streamsize>(ext.byte_len));
        CHECK(file.good());
        cursor += ext.byte_len;
    }
    CHECK(cursor == 15);
    CHECK(std::ranges::equal(disk_bytes, std::span(expected).subspan(3, 15)));
    plan.disk_read_extents.front().file_offset = 0;
    test::throws<std::invalid_argument>([&] { cache.restore(query, plan, output); });
    CHECK(cache.promote(query) == 2);
    output.fill(std::byte{});
    CHECK(cache.restore(query, output) == Match{2, 4, 1});
    CHECK(output == expected);
    CHECK(cache.restore(a, output) == Match{2, 4, 0});
    CHECK(std::ranges::equal(payload_a, std::span(output).first(18)));
    CHECK(cache.check_invariants());
}
