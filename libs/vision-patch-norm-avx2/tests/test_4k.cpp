#include "support.hpp"

int main() {
    const test::Picture source(3840, 2160);
    std::array<vpn::Roi, 6> grid{};
    for (int i = 0; i < 6; ++i) {
        grid[i] = {i % 3 * 1280, i / 3 * 1080, 1280, 1080};
    }
    for (const auto filter : {vpn::Filter::bilinear, vpn::Filter::bicubic}) {
        const auto whole = test::parity(source.view(), std::array{source.full()},
                                         test::options(448, 448, 0, filter));
        const auto six = test::parity(source.view(), grid, test::options(448, 448, 14, filter));
        std::printf("%s max_abs_err whole = %.9g, six tiles = %.9g\n",
                    filter == vpn::Filter::bilinear ? "bilinear" : "bicubic", whole, six);
    }
    return 0;
}
