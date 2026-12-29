#include "support.hpp"

#include <algorithm>
#include <limits>

int main() {
    using wpk::Status;
    wpk::Layout result{};
    for (auto r : {0u, 1u, 3u, 7u, 16u})
        CHECK(wpk::describe({1, 1, 17, r}, result) == Status::invalid_shape);
    CHECK(wpk::describe({1, 1, 0, 2}, result) == Status::invalid_shape);
    constexpr auto max64 = std::numeric_limits<std::uint64_t>::max();
    constexpr auto max32 = std::numeric_limits<std::uint32_t>::max();
    CHECK(wpk::describe({max64, 2, 1, 2}, result) == Status::overflow);
    CHECK(wpk::describe({1, max64, 1, 4}, result) == Status::overflow);
    CHECK(wpk::describe({1, 1, max32, 8, max32}, result) == Status::overflow);
    CHECK(wpk::describe({max64 / 4, 8, 1, 2}, result) == Status::overflow);
    CHECK(wpk::describe({max64 / 16, 1, 1, 8, 1}, result) == Status::overflow);
    CHECK(wpk::describe({2, max64 / 4, 1, 2}, result) == Status::overflow);
    CHECK(result.packed_bytes == 0);

    for (auto s : {wpk::Shape{0, 9, 17, 2}, wpk::Shape{9, 0, 34, 8, 4}, wpk::Shape{0, 0, 1, 4}}) {
        std::array<std::byte, 64> header{};
        CHECK(wpk::pack(s, {}, header) == Status::ok);
        CHECK(wpk::inspect(header, result) == Status::ok);
        CHECK(result.packed_bytes == 64 && result.raw_bytes == 0 && result.shape == s);
        CHECK(wpk::unpack(header, {}) == Status::ok);
    }

    const auto l = test::layout({5, 3, 34, 4, 2});
    test::Bytes raw(l.raw_bytes);
    test::fill_bytes(raw);
    const test::Bytes sentinel(l.packed_bytes + 11, std::byte{0xf1});
    auto packed = sentinel;
    CHECK(wpk::pack(l.shape, std::span{raw}.subspan(1), packed) == Status::short_input);
    CHECK(wpk::pack(l.shape, raw, std::span{packed}.first(l.packed_bytes - 1)) == Status::short_output);
    CHECK(wpk::pack(l.shape, std::span{packed}.subspan(1), packed) == Status::overlap);
    CHECK(wpk::pack(l.shape, packed, std::span{packed}.subspan(3)) == Status::overlap);
    CHECK(packed == sentinel);
    CHECK(wpk::pack(l.shape, raw, packed) == Status::ok);
    CHECK(std::equal(packed.begin() + l.packed_bytes, packed.end(), sentinel.begin()));
    auto out = sentinel;
    for (std::size_t n = 0; n < l.packed_bytes; ++n)
        CHECK(wpk::unpack(std::span{packed}.first(n), out) == Status::short_input);
    CHECK(wpk::unpack(packed, std::span{out}.first(raw.size() - 1)) == Status::short_output);
    CHECK(wpk::unpack(packed, std::span{packed}.subspan(4)) == Status::overlap);
    CHECK(out == sentinel);
    CHECK(wpk::unpack(packed, out) == Status::ok);
    CHECK(std::equal(raw.begin(), raw.end(), out.begin()));
    CHECK(std::equal(out.begin() + l.raw_bytes, out.end(), sentinel.begin()));

    test::Bytes adjacent(l.packed_bytes + l.raw_bytes);
    auto all = std::span{adjacent};
    std::copy(raw.begin(), raw.end(), all.begin());
    CHECK(wpk::pack(l.shape, all, all.subspan(l.raw_bytes)) == Status::ok);
    std::fill_n(all.begin(), l.raw_bytes, std::byte{});
    CHECK(wpk::unpack(all.subspan(l.raw_bytes), all) == Status::ok);
    CHECK(std::equal(raw.begin(), raw.end(), all.begin()));
}
