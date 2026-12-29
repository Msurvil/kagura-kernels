#include "support.hpp"

namespace fx {

void parity(unsigned type, const fx::Bytes& packed, const fx::Bytes& expected) {
    const fx::u64 n = expected.size() / 4;
    const auto reference = fx::safe({{"w", "F32", {n}, expected}});
    const auto model = fx::gguf({{"w", type, {n}, packed}});
    const auto m = fx::metrics(reference, model);
    CHECK(m.samples == n && m.non_finite == 0);
    CHECK(m.max_abs_err == 0 && m.rmse == 0 && m.cosine == 1 && std::isinf(m.sqnr_db));
}

void k_blocks() {
    fx::Bytes q2(84), q3(110), q4(144), q5(176), q6(210), q8(292);
    for (unsigned i = 0; i < 16; ++i) {
        q2[i] = 0x12;
        q6[192 + i] = 255;
    }
    q2[81] = q2[83] = q3[109] = q4[1] = q4[3] = q5[1] = q5[3] = q6[209] = 60;
    q8[2] = 128;
    q8[3] = 63;
    for (unsigned i = 0; i < 8; ++i) q3[96 + i] = 0x11;
    for (unsigned i = 0; i < 4; ++i) {
        q3[104 + i] = 0xaa;
        q4[4 + i] = q5[4 + i] = 0x42;
        q4[8 + i] = q5[8 + i] = 0x41;
        q4[12 + i] = q5[12 + i] = 0x13;
    }
    q2[16 + 32 + 30] = 0xc0;
    q3[31] = 128;
    q3[32 + 32 + 31] = 0x80;
    q4[16 + 127] = 0x30;
    q5[16 + 31] = 128;
    q5[48 + 127] = 0x30;
    q6[127] = 0x90;
    q6[128 + 63] = 0xc0;
    q8[4 + 255] = 0x80;
    fx::Bytes r2, r3, r4, r5, r6, r8;
    for (int i = 0; i < 256; ++i) {
        fx::append(r2, fx::floats({i == 254 ? 5.f : -1.f}));
        fx::append(r3, fx::floats({i == 255 ? 2.f : -4.f}));
        const float base = i < 128 ? -1.f : -17.f;
        fx::append(r4, fx::floats({i == 255 ? 40.f : base}));
        fx::append(r5, fx::floats({i == 255 ? 344.f : base}));
        fx::append(r6, fx::floats({i == 255 ? -25.f : 32.f}));
        fx::append(r8, fx::floats({i == 255 ? -128.f : 0.f}));
    }
    fx::parity(10, q2, r2);
    fx::parity(11, q3, r3);
    fx::parity(12, q4, r4);
    fx::parity(13, q5, r5);
    fx::parity(14, q6, r6);
    fx::parity(15, q8, r8);
}

} // namespace fx

int main() {
    fx::parity(1, {1, 0, 0, 128, 0, 188, 255, 123}, fx::floats({0x1p-24f, 0, -1, 65504}));
    fx::parity(30, {0, 63, 128, 191, 1, 0}, fx::floats({0.5f, -1, 0x1p-133f}));
    fx::parity(24, {128, 127}, fx::floats({-128, 127}));

    fx::Bytes q8{0, 56}, mx4{128}, mx8{126}, bf, ref4, ref8;
    for (int i = 0; i < 32; ++i) {
        q8.push_back(static_cast<std::uint8_t>(i - 16));
        fx::append(bf, fx::repeated((i - 16) * 0.5f, 1, true));
        if (i < 16) mx4.push_back(static_cast<std::uint8_t>(i | ((15 - i) << 4)));
        constexpr float expected[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        fx::append(ref4, fx::repeated(expected[i < 16 ? i : 31 - i], 1, true));
        constexpr std::uint8_t codes[] = {0x01, 0x38, 0xc0, 0x7e};
        constexpr float values[] = {0x1p-10f, 0.5f, -1, 224};
        mx8.push_back(codes[i % 4]);
        fx::append(ref8, fx::repeated(values[i % 4], 1, true));
    }
    const auto a = fx::safe({
        {"q", "BF16", {32}, bf}, {"mx4", "BF16", {32}, ref4}, {"mx8", "BF16", {32}, ref8}
    });
    const auto b = fx::gguf({
        {"q", 8, {32}, q8}, {"mx4", 39, {32}, mx4}, {"mx8", 0x3846584d, {32}, mx8}
    });
    const auto r = fx::diff(a, b);
    CHECK(r.counts[4] == 3 && r.top.empty() && r.passed());
    for (const auto& t : r.tensors) CHECK(t.metrics->samples == 32 && t.metrics->rmse == 0);
    const auto extended = fx::safe({
        {"q", "Q8_0", {32}, q8}, {"mx4", "MXFP4", {32}, mx4}, {"mx8", "MXFP8", {32}, mx8}
    });
    CHECK(fx::diff(b, extended).counts[0] == 3);
    CHECK(fx::diff(a, extended).top.empty());

    for (const unsigned id : {2u, 3u, 6u, 7u}) {
        const bool affine = (id % 2) != 0;
        const bool five = id >= 6;
        fx::Bytes packed{0, 60};
        if (affine) fx::put(packed, 0xbc00, 2);
        if (five) fx::put(packed, 0xffff0000, 4);
        fx::append(packed, fx::Bytes(16, 0x74));
        auto ref = fx::repeated(affine ? 3.f : five ? -12.f : -4.f, 16);
        fx::append(ref, fx::repeated(affine ? (five ? 22.f : 6.f) : five ? 7.f : -1.f, 16));
        fx::parity(id, packed, ref);
    }
    fx::k_blocks();

    // Scalar storage uses the same FP32 conversion on either side.
    const auto scalars = fx::safe({
        {"a", "F8_E4M3", {3}, {1, 0xb8, 0x7e}},
        {"b", "F8_E5M2", {3}, {1, 0xbc, 0x7b}},
        {"c", "F8_E8M0", {3}, {0, 127, 128}},
        {"d", "F64", {1}, {0, 0, 0, 0, 0, 0, 0xf8, 0xbf}},
        {"e", "I16", {1}, {0, 0x80}},
        {"f", "I32", {1}, fx::Bytes(4, 0xff)},
        {"g", "I64", {1}, fx::Bytes(8, 0xff)},
        {"h", "U16", {1}, {0, 1}},
        {"i", "U32", {1}, {0, 0, 1, 0}},
        {"j", "U64", {1}, {0, 0, 0, 0, 1, 0, 0, 0}},
        {"k", "BOOL", {2}, {0, 1}}
    });
    const auto expected = fx::safe({
        {"a", "F32", {3}, fx::floats({0x1p-9f, -1, 448})},
        {"b", "F32", {3}, fx::floats({0x1p-16f, -1, 57344})},
        {"c", "F32", {3}, fx::floats({0x1p-127f, 1, 2})},
        {"d", "F32", {1}, fx::floats({-1.5f})},
        {"e", "F32", {1}, fx::floats({-32768})},
        {"f", "F32", {1}, fx::floats({-1})},
        {"g", "F32", {1}, fx::floats({-1})},
        {"h", "F32", {1}, fx::floats({256})},
        {"i", "F32", {1}, fx::floats({65536})},
        {"j", "F32", {1}, fx::floats({0x1p32f})},
        {"k", "U8", {2}, {0, 1}}
    });
    const auto scalar_report = fx::diff(scalars, expected);
    CHECK(scalar_report.passed() && scalar_report.top.empty() && scalar_report.counts[4] == 11);
    fx::Bytes q81{0, 60, 0, 80};
    fx::append(q81, fx::Bytes(32, 1));
    fx::parity(9, q81, fx::repeated(1, 32));
}
