#include "test.hpp"

namespace test {
void run() {
    RowRepacker engine(65537);
    const auto meta = pattern(47);
    for (const auto align : {64u, 4096u}) {
        for (const auto d : {32u, 64u, 96u, 512u, 2048u, 4128u}) {
            for (const auto n : {0u, 1u, 7u, 353u}) {
                const auto g = d / 32;
                auto c = pattern(n * d, 1147);
                auto s = pattern(n * g, 32);
                // Exercise every possible encoding, including exceptional FP8 values.
                for (std::size_t i = 0; i < std::min<std::size_t>(256, c.size()); ++i)
                    c[i] = static_cast<std::byte>(i);
                for (std::size_t i = 0; i < std::min<std::size_t>(256, s.size()); ++i)
                    s[i] = static_cast<std::byte>(255 - i);

                Memory shared(pattern(19 + c.size() + s.size() + 17));
                shared.write_at(5, c);
                shared.write_at(19 + c.size(), s);
                Memory packed, scalar;
                const Region codes{shared, 5};
                const Region scales{shared, 19 + c.size()};
                auto h = engine.pack(codes, scales, packed, {n, d}, {align, meta});
                engine.pack(codes, scales, scalar, {n, d}, {align, meta, false});
                CHECK(scalar.data == packed.data);
                const auto stride = (d + g + align - 1) / align * align;
                CHECK(h.row_stride_bytes == stride);
                CHECK(h.payload_offset == align);
                CHECK(packed.size() == align + n * stride + meta.size());
                CHECK(equal(Bytes{packed.data}.last(meta.size()), meta));
                for (std::size_t i = 0; i < n; ++i) {
                    auto row = Bytes{packed.data}.subspan(align + i * stride, stride);
                    CHECK(equal(row.first(d), Bytes{c}.subspan(i * d, d)));
                    CHECK(equal(row.subspan(d, g), Bytes{s}.subspan(i * g, g)));
                    for (auto b : row.subspan(d + g)) CHECK(b == std::byte{});
                }
                Data scratch(stride * 3 + 5);
                RowReader(packed).verify(scratch);

                Memory back_c(pattern(1500)), back_s(pattern(500));
                const auto decoded = engine.unpack(packed, back_c, back_s);
                CHECK(decoded.encode() == h.encode());
                CHECK(back_c.data == c);
                CHECK(back_s.data == s);
            }
        }
    }
}
} // namespace test
