#include "support.hpp"

int main() {
    const test::Picture source(83, 47, 19);
    const std::array tiles{vpn::Roi{0, 0, 31, 29}, vpn::Roi{32, 4, 51, 43},
                           vpn::Roi{13, 11, 5, 7}, vpn::Roi{0, 0, 31, 29},
                           vpn::Roi{82, 46, 1, 1}};
    for (auto filter : {vpn::Filter::bilinear, vpn::Filter::bicubic}) {
        for (int patch : {0, 7}) {
            const auto opt = test::options(35, 21, patch, filter);
            const auto batch = test::run<float>(source.view(), tiles, opt, test::fast());
            const auto bf16 = test::run<vpn::BFloat16>(source.view(), tiles, opt, test::fast());
            std::size_t index = 0;
            for (const auto& tile : tiles) {
                test::Picture crop(tile.width, tile.height);
                for (int y = 0; y < tile.height; ++y) {
                    const auto* line = source.bytes.data() + (tile.y + y) * source.stride + tile.x * 3;
                    std::copy_n(line, crop.stride, crop.bytes.data() + y * crop.stride);
                }
                const auto gold = test::run<float>(crop.view(), std::array{crop.full()}, opt,
                                                   vpn::Backend::scalar);
                for (float value : gold) {
                    test::require(batch[index] == value, "batch differs from isolated ROI");
                    test::require(bf16[index] == vpn::to_bfloat16(value), "BF16 tile mismatch");
                    ++index;
                }
            }
            const auto repeated = vpn::requirements(source.view(), tiles, opt);
            const auto largest = vpn::requirements(source.view(), std::array{tiles[1]}, opt);
            test::require(repeated.workspace_bytes == largest.workspace_bytes, "scratch grew with batch");
        }
    }
    return 0;
}
