#include "support.hpp"

#include <algorithm>

namespace test {

void roundtrip(wpk::Shape s) {
    const auto l = test::layout(s);
    test::Bytes raw(l.raw_bytes + 1);
    test::fill_bytes(raw);
    const auto input = std::span{raw}.subspan(1);
    test::Bytes encoded(l.packed_bytes + 3);
    auto packed = std::span{encoded}.subspan(3);
    test::Bytes output(l.raw_bytes + 7);
    auto decoded = std::span{output}.subspan(7);
    CHECK(wpk::pack(s, input, packed) == wpk::Status::ok);
    wpk::Layout actual{};
    CHECK(wpk::inspect(packed, actual) == wpk::Status::ok);
    CHECK(actual.shape == s);
    CHECK(actual.raw_bytes == input.size());
    CHECK(actual.packed_bytes == packed.size());
    CHECK(wpk::unpack(packed, decoded) == wpk::Status::ok);
    CHECK(std::equal(input.begin(), input.end(), decoded.begin()));
}

} // namespace test

int main() {
    for (auto r : test::factors)
        for (auto b : test::widths)
            for (auto t : {0u, 1u, 7u, 16u, 41u})
                for (auto n : {1u, 2u, 3u, 7u, 8u, 13u, 17u, 31u})
                    for (auto k : {1u, 2u, 5u, 16u, 37u})
                        test::roundtrip({n, k, b, r, t});
    test::roundtrip({257, 521, 34, 4, 13});
}
