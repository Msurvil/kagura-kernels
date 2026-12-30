#include "support.hpp"

int main() {
    const test::Picture image(13, 17, 5);
    const std::array corners{vpn::Roi{0, 0, 1, 1}, vpn::Roi{12, 16, 1, 1}, vpn::Roi{4, 5, 1, 1}};
    for (auto filter : {vpn::Filter::bilinear, vpn::Filter::bicubic}) {
        const auto out = test::run<float>(image.view(), corners, {29, 31, 0, filter});
        for (std::size_t tile = 0; tile < corners.size(); ++tile) {
            const auto roi = corners[tile];
            for (std::size_t c = 0; c < 3; ++c) {
                const auto sample = image.bytes[roi.y * image.stride + 3 * roi.x + c];
                for (std::size_t i = 0; i < 29 * 31; ++i) {
                    test::require(out[(tile * 3 + c) * 29 * 31 + i] == static_cast<float>(sample / 255.0),
                                  "single pixel ROI sampled a neighbor");
                }
            }
        }
        for (const auto& shape : {std::array{1, 1}, std::array{1, 101}, std::array{127, 1},
                                  std::array{2, 2}, std::array{3, 5}}) {
            const test::Picture src(shape[0], shape[1]);
            for (const auto& dst : {std::array{1, 1}, std::array{1, 7}, std::array{11, 1},
                                    std::array{17, 19}}) {
                test::parity(src.view(), std::array{src.full()}, test::options(dst[0], dst[1], 0, filter));
            }
        }
        test::Picture constant(149, 89);
        std::fill(constant.bytes.begin(), constant.bytes.end(), 173);
        const auto flat = test::run<float>(constant.view(), std::array{constant.full()}, {7, 3, 0, filter});
        for (const auto sample : flat) {
            test::require(sample == static_cast<float>(173 / 255.0), "constant color drift");
        }
    }

    // Half-pixel centers extend outside a two-sample edge. Bicubic negative
    // lobes overshoot the endpoints and must be clipped after both passes.
    const std::array<std::uint8_t, 6> step{0, 255, 0, 255, 0, 255};
    for (auto filter : {vpn::Filter::bilinear, vpn::Filter::bicubic}) {
        const auto values = test::run<float>({step, 2, 1, 6}, std::array{vpn::Roi{0, 0, 2, 1}},
                                             {5, 1, 0, filter});
        test::require(values[0] == 0 && values[2] == 0.5f && values[4] == 1 &&
                      values[5] == 1 && values[9] == 0, "edge clamp or clipping");
    }
    return 0;
}
