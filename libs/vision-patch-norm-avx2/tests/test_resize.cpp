#include "support.hpp"

namespace {

// Independent 2D convolution using unbounded sample positions, explicit
// clamping per sample and the expanded Catmull-Rom polynomials.
double weight(double distance, vpn::Filter filter) {
    const double x = std::abs(distance);
    if (filter == vpn::Filter::bilinear) {
        return std::max(0.0, 1.0 - x);
    }
    if (x < 1.0) {
        return 1.5 * x * x * x - 2.5 * x * x + 1.0;
    }
    if (x < 2.0) {
        return -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0;
    }
    return 0.0;
}

float expected(vpn::Image image, vpn::Roi roi, const vpn::Options& opt, int x, int y, int c) {
    const auto sx = static_cast<double>(roi.width) / opt.width;
    const auto sy = static_cast<double>(roi.height) / opt.height;
    const double cx = (x + 0.5) * sx - 0.5;
    const double cy = (y + 0.5) * sy - 0.5;
    const double dx = std::max(1.0, sx);
    const double dy = std::max(1.0, sy);
    double value = 0;
    double total = 0;
    for (int j = static_cast<int>(std::floor(cy - 2 * dy)); j <= cy + 2 * dy; ++j) {
        for (int i = static_cast<int>(std::floor(cx - 2 * dx)); i <= cx + 2 * dx; ++i) {
            const double w = ::weight((cx - i) / dx, opt.filter) * ::weight((cy - j) / dy, opt.filter);
            const auto column = roi.x + std::clamp(i, 0, roi.width - 1);
            const auto line = roi.y + std::clamp(j, 0, roi.height - 1);
            value += w * image.pixels[line * image.stride_bytes + 3 * column + c];
            total += w;
        }
    }
    const auto unit = std::clamp(value / total, 0.0, 255.0) / 255.0;
    return static_cast<float>((unit - opt.mean[c]) / opt.stddev[c]);
}

} // namespace

int main() {
    const test::Picture source(39, 31, 7);
    const std::array tiles{vpn::Roi{3, 2, 31, 23}};
    for (auto filter : {vpn::Filter::bilinear, vpn::Filter::bicubic}) {
        for (const auto& shape : {std::array{43, 29}, std::array{7, 5}, std::array{1, 1},
                                  std::array{9, 30}, std::array{31, 23}}) {
            const auto opt = test::options(shape[0], shape[1], 0, filter);
            for (auto backend : {vpn::Backend::scalar, test::fast()}) {
                const auto out = test::run<float>(source.view(), tiles, opt, backend);
                for (int c = 0; c < 3; ++c) {
                    for (int y = 0; y < opt.height; ++y) {
                        for (int x = 0; x < opt.width; ++x) {
                            const float gold = ::expected(source.view(), tiles[0], opt, x, y, c);
                            const float value = out[(c * opt.height + y) * opt.width + x];
                            test::require(std::abs(value - gold) <= 1e-5f, "2D convolution mismatch");
                        }
                    }
                }
            }
        }
    }
    // A single center impulse would be 1.0 without widened downsampling.
    test::Picture impulse(7, 1);
    std::fill(impulse.bytes.begin(), impulse.bytes.end(), 0);
    impulse.bytes[9] = 255;
    const auto out = test::run<float>(impulse.view(), std::array{impulse.full()},
                                      {1, 1, 0, vpn::Filter::bilinear});
    test::require(std::abs(out[0] - 1.0f / 7) < 1e-6f, "missing antialias filter");
    return 0;
}
