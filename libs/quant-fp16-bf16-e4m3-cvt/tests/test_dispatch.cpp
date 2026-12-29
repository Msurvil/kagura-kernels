#include "check.hpp"

#include <cstring>

int main() {
    using enum fp_cvt::format;
    using fp_cvt::backend;
    using fp_cvt::convert;
    constexpr auto invalid = static_cast<fp_cvt::format>(255);
    float source = 1.0f;
    std::uint16_t out = 0xabcd;
    CHECK(fp_cvt::width(invalid) == 0);
    CHECK(!convert(invalid, &source, fp16, &out, 1));
    CHECK(!convert(fp32, &source, invalid, &out, 1));
    CHECK(!convert(fp32, &source, fp16, &out, 1, static_cast<backend>(3)));
    CHECK(!convert(fp32, nullptr, fp16, &out, 1));
    CHECK(!convert(fp32, &source, fp16, nullptr, 1));
    CHECK(!convert(fp32, &source, fp16, &out, (std::numeric_limits<std::size_t>::max)()));
    CHECK(out == 0xabcd);
    CHECK(convert<fp16, fp32>(nullptr, nullptr, 0));
    const bool available = fp_cvt::avx2_available();
    CHECK(convert<fp16, fp32>(&source, &out, 1, backend::avx2) == available);
    CHECK(out == (available ? 0x3c00 : 0xabcd));
    CHECK(convert<fp16, fp32>(&source, &out, 1));
    CHECK(out == 0x3c00);

    test::each_format([]<fp_cvt::format F> {
        using T = fp_cvt::storage_t<F>;
        static_assert(fp_cvt::width(F) == sizeof(T));
        std::array<T, 19> src{}, dst{};
        for (std::size_t i = 0; i < src.size(); ++i) {
            if constexpr (F == fp32) src[i] = test::as_float(0xff800001u + static_cast<unsigned>(i));
            else src[i] = static_cast<T>(0x7f81 + i);
        }
        CHECK(fp_cvt::convert<F, F>(src.data(), dst.data(), src.size()));
        CHECK(std::memcmp(src.data(), dst.data(), src.size() * sizeof(T)) == 0);
    });
}
