#include "support.hpp"

int main() {
    float worst = 0;
    for (const auto filter : {vpn::Filter::bilinear, vpn::Filter::bicubic}) {
        for (int i = 1; i <= 65; ++i) {
            const test::Picture source(i, (i * 17) % 59 + 1, i % 8, i);
            const auto opt = test::options(67 - i, (i * 13) % 71 + 1, 0, filter);
            worst = std::max(worst, test::parity(source.view(), std::array{source.full()}, opt));
        }
        const test::Picture prime(257, 193, 3);
        for (const auto& opt : {test::options(149, 97, 0, filter), test::options(331, 211, 0, filter),
                                test::options(12, 18, 3, filter), test::options(112, 70, 14, filter),
                                test::options(35, 315, 5, filter), test::options(1, 1, 1, filter)}) {
            worst = std::max(worst, test::parity(prime.view(), std::array{prime.full()}, opt));
        }
    }
    std::printf("AVX2/FMA available = %d, max_abs_err = %.9g\n", vpn::avx2_available(), worst);
    return 0;
}
