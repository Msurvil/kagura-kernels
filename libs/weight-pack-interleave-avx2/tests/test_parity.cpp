#include "support.hpp"

#include <algorithm>

int main() {
    using wpk::Status;
    constexpr auto portable = wpk::Backend::portable;
    std::printf("Selected implementation: %s\n", wpk::avx2_available() ? "AVX2" : "portable");
    for (auto r : test::factors) {
        for (auto b : test::widths) {
            for (auto t : {0u, 2u, 4u, 9u, 32u}) {
                const auto l = test::layout({r * 3 + 1, 43, b, r, t});
                test::Bytes src(l.raw_bytes), ref(l.packed_bytes), decoded(l.raw_bytes);
                test::Bytes fast(l.packed_bytes, std::byte{0xff});
                test::fill_bytes(src, t + r * b);
                CHECK(wpk::pack(l.shape, src, ref, portable) == Status::ok);
                CHECK(wpk::pack(l.shape, src, fast) == Status::ok);
                CHECK(fast == ref);
                CHECK(wpk::unpack(fast, decoded, portable) == Status::ok);
                CHECK(src == decoded);
                std::fill(decoded.begin(), decoded.end(), std::byte{});
                CHECK(wpk::unpack(ref, decoded) == Status::ok);
                CHECK(src == decoded);
            }
        }
    }
    test::Bytes data(4099);
    test::fill_bytes(data);
    for (std::size_t i = 0; i <= data.size(); ++i) {
        const auto v = std::span{data}.subspan(i);
        CHECK(wpk::crc32c(v) == wpk::crc32c(v, portable));
    }
}
