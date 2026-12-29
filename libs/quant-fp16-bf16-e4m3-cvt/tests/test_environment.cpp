#include "check.hpp"

#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#include <immintrin.h>
#endif

int main() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
    if (!fp_cvt::avx2_available()) return 0;
    constexpr std::array examples{
        0x80000000u, 0x00000001u, 0x80008001u, 0x007fffffu, 0x7f800001u, 0xffa00001u,
        0x7f7fffffu, 0x7f800000u, 0x33000001u, 0x3f880001u, 0xc7000123u, 0x387fe000u,
        0xff800000u, 0x3f900000u, 0x3f801000u, 0x3f808000u, 0x3fb00001u, 0x80800000u};
    test::each_pair([&]<fp_cvt::format From, fp_cvt::format To> {
        std::array<fp_cvt::storage_t<From>, examples.size()> in{};
        std::array<fp_cvt::storage_t<To>, examples.size()> ref{}, actual{};
        for (std::size_t i = 0; i < in.size(); ++i) {
            if constexpr (From == fp_cvt::format::fp32) in[i] = test::as_float(examples[i]);
            else in[i] = static_cast<fp_cvt::storage_t<From>>(examples[i] >> (32 - 8 * sizeof(in[i])));
        }
        CHECK(fp_cvt::convert<To, From>(in.data(), ref.data(), in.size(), fp_cvt::backend::scalar));
        const unsigned saved = _mm_getcsr();
        for (unsigned rounding = 0; rounding < 4; ++rounding) {
            // Check unmasked exceptions as well as preexisting flags,
            // flush-to-zero and denormals-are-zero.
            for (unsigned controls : {0u, 0x1f81u, 0x9fc1u}) {
                const unsigned mode = (rounding << 13) | controls;
                _mm_setcsr(mode);
                const bool ok = fp_cvt::convert<To, From>(in.data(), actual.data(), in.size(),
                                                          fp_cvt::backend::avx2);
                const unsigned after = _mm_getcsr();
                _mm_setcsr(saved);
                CHECK(ok && mode == after);
                CHECK(std::memcmp(ref.data(), actual.data(), in.size() * sizeof(ref[0])) == 0);
            }
        }
    });
#endif
}
