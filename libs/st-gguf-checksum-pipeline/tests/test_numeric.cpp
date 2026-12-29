#include "support.hpp"
#include <cmath>

int main() {
    using namespace stgguf;
    for (unsigned i = 0; i < 65536; ++i) {
        int exp = static_cast<int>((i >> 10) & 31);
        if (exp == 31) continue;
        auto value = std::ldexp(static_cast<float>((i & 1023) + (exp ? 1024 : 0)),
                                exp ? exp - 25 : -24);
        test::check(to_half((i & 32768) ? -value : value) == i);
    }
    test::check(to_half(0x1p-25f) == 0 && to_half(0x1.8p-24f) == 2);
    test::check(to_half(1.00048828125f) == 0x3c00 && to_half(1.00146484375f) == 0x3c02);
    test::check(to_half(65519.0f) == 0x7bff && to_half(65520.0f) == 0x7c00);
    test::check(to_half(-std::numeric_limits<float>::infinity()) == 0xfc00);
    test::check((to_half(std::numeric_limits<float>::quiet_NaN()) & 0x7e00) == 0x7e00);

    std::array<std::uint8_t, 64> out{};
    for (const auto dtype : {DType::bf16, DType::f32}) {
        auto encode = dtype == DType::f32 ? test::f32 : test::bf16;
        const auto half = encode(-2.5f) + encode(1.0f) + encode(-0.0f);
        test::check(convert_chunk(dtype, Target::f16, test::view(half), out) == 6);
        test::check(out[0] == 0 && out[1] == 0xc1 && out[2] == 0 && out[3] == 0x3c &&
                    out[4] == 0 && out[5] == 0x80);
        std::string input = encode(-127) + encode(127) + encode(0.5f) + encode(-0.5f);
        input.resize(dtype == DType::f32 ? 128 : 64, 0);
        test::check(convert_chunk(dtype, Target::q8_0, test::view(input), out) == 34);
        test::check(out[0] == 0 && out[1] == 0x3c && out[2] == 129 && out[3] == 127 &&
                    out[4] == 1 && out[5] == 255 && out[33] == 0);
        input = encode(480) + encode(-1) + encode(1.0625f) + encode(1.1875f) + encode(0x1p-9f);
        input.resize(dtype == DType::f32 ? 128 : 64, 0);
        test::check(convert_chunk(dtype, Target::mxfp8, test::view(input), out) == 33);
        test::check(out[0] == 127 && out[1] == 126 && out[2] == 184 && out[3] == 56 &&
                    out[4] == 58 && out[5] == 1 && out[32] == 0);
        input = encode(0x1.fcp-24f);
        input.resize(dtype == DType::f32 ? 128 : 64, 0);
        test::check(convert_chunk(dtype, Target::q8_0, test::view(input), out) == 34);
        test::check(out[0] == 0 && out[1] == 0 && out[2] == 127);
        input.assign(input.size(), 0);
        for (auto target : {Target::q8_0, Target::mxfp8}) {
            out.fill(255);
            auto n = convert_chunk(dtype, target, test::view(input), out);
            for (std::size_t i = 0; i < n; ++i) test::check(!out[i]);
        }
    }
    std::string nonfinite = test::f32(std::numeric_limits<float>::infinity());
    nonfinite.resize(128);
    for (auto target : {Target::q8_0, Target::mxfp8})
        test::rejects([&] { (void)convert_chunk(DType::f32, target, test::view(nonfinite), out); });
    test::rejects([&] { (void)convert_chunk(DType::bf16, Target::q8_0, test::view("ab"), out); });
    test::rejects([&] { (void)convert_chunk(DType::f32, Target::f16, test::view("abc"), out); });
    test::rejects([&] { (void)convert_chunk(DType::f32, Target::f16, test::view("abcd"), {}); });
}
