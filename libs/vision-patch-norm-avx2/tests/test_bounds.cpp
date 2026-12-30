#include "support.hpp"

#include <limits>

int main() {
    using Status = vpn::Status;
    const test::Picture source(23, 17, 9);
    const auto image = source.view();
    const std::array tiles{source.full(), vpn::Roi{5, 4, 9, 9}};
    const auto opt = test::options(14, 21, 7, vpn::Filter::bicubic);
    const auto sizes = vpn::requirements(image, tiles, opt);
    test::require(sizes.status == Status::ok, "valid bounds");
    constexpr std::byte marker{0x5a};
    std::vector<float> output(sizes.elements + 2, -99);
    std::vector<std::byte> workspace(sizes.workspace_bytes + 16, marker);
    const auto dest = std::span{output}.subspan(1, sizes.elements);
    const auto scratch = std::span{workspace}.subspan(1, sizes.workspace_bytes);
    const auto invalid = [&](vpn::Image src, std::span<const vpn::Roi> rois,
                             const vpn::Options& options, Status expected) {
        const auto req = vpn::requirements(src, rois, options);
        test::require(req.status == expected && req.elements == 0 && req.workspace_bytes == 0,
                      "sizing should fail");
        test::require(vpn::preprocess(src, rois, options, dest, scratch) == expected,
                      "execution should fail before writing");
    };
    for (auto roi : {vpn::Roi{-1, 0, 1, 1}, vpn::Roi{0, -1, 1, 1}, vpn::Roi{0, 0, 0, 1},
                     vpn::Roi{0, 0, 1, -1}, vpn::Roi{1, 0, 23, 1}, vpn::Roi{0, 16, 1, 2},
                     vpn::Roi{std::numeric_limits<int>::max(), 0, 10, 1}}) {
        invalid(image, std::array{tiles[0], roi}, opt, Status::roi_out_of_bounds);
    }
    invalid(image, {}, opt, Status::invalid_argument);
    invalid({image.pixels, 23, 17, 68}, tiles, opt, Status::invalid_argument);
    invalid({image.pixels, 23, 0, 69}, tiles, opt, Status::invalid_argument);
    invalid({image.pixels.first(image.pixels.size() - 1), 23, 17, image.stride_bytes},
            tiles, opt, Status::insufficient_input);
    invalid({image.pixels, 23, 2, std::numeric_limits<std::size_t>::max()}, tiles, opt,
            Status::size_overflow);
    for (auto bad : {vpn::Options{0, 1}, vpn::Options{1, -1}, vpn::Options{4, 4, -1},
                     vpn::Options{4, 5, 2}, vpn::Options{3, 8, 2},
                     vpn::Options{1, 1, 0, static_cast<vpn::Filter>(99)}}) {
        invalid(image, tiles, bad, Status::invalid_argument);
    }
    for (auto sigma : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                       std::numeric_limits<float>::quiet_NaN()}) {
        auto bad = opt;
        bad.stddev[1] = sigma;
        invalid(image, tiles, bad, Status::invalid_argument);
    }
    auto bad = opt;
    bad.mean[2] = std::numeric_limits<float>::quiet_NaN();
    invalid(image, tiles, bad, Status::invalid_argument);
    constexpr int largest = std::numeric_limits<int>::max();
    invalid(image, tiles, {largest, largest}, Status::size_overflow);
    test::require(vpn::preprocess(image, tiles, opt, dest.first(dest.size() - 1), scratch)
                      == Status::insufficient_output, "short output");
    test::require(vpn::preprocess(image, tiles, opt, dest, scratch.subspan(1))
                      == Status::insufficient_workspace, "short workspace");
    test::require(vpn::preprocess(image, tiles, opt, dest, scratch, static_cast<vpn::Backend>(42))
                      == Status::invalid_argument, "unknown backend");
    if (!vpn::avx2_available()) {
        test::require(vpn::preprocess(image, tiles, opt, dest, scratch, vpn::Backend::avx2)
                          == Status::unsupported_backend, "unsupported CPU");
    }
    for (float value : output) {
        test::require(value == -99, "invalid call modified output");
    }
    for (std::size_t offset = 1; offset <= 8; ++offset) {
        std::fill(workspace.begin(), workspace.end(), marker);
        const auto space = std::span{workspace}.subspan(offset, sizes.workspace_bytes);
        test::require(vpn::preprocess(image, tiles, opt, dest, space) == Status::ok,
                      "valid buffer rejected");
        test::require(workspace[offset - 1] == marker && workspace[offset + space.size()] == marker,
                      "workspace guard overwritten");
        test::require(output.front() == -99 && output.back() == -99, "output guard overwritten");
    }
    return 0;
}
