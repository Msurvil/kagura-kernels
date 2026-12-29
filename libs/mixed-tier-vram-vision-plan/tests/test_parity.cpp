#include "oracle.hpp"

#include <array>

using namespace vision_plan;

namespace {

void compare(Config c, Residency start, std::uint32_t demand) {
    const VisionPeak peak{demand / 2, demand - demand / 2};
    oracle::verify(c, start, peak, solve_eviction(c, start, peak));
}

} // namespace

int main() {
    // Every deficit through the first impossible MiB, with both floors nonzero.
    for (std::uint16_t p = 1; p <= 12; ++p) {
        for (std::uint16_t s = 1; s <= 12; ++s) {
            Config c{{3, 1, 0, 2}, p, s, 2, 1};
            for (std::uint32_t k = 0; k <= 6; ++k) {
                for (std::uint32_t d = 0; d <= 6; ++d) {
                    const Residency start{k + 2, d + 1};
                    c.hard_ceiling_mib = static_cast<std::uint32_t>(c.resident_mib(start));
                    for (std::uint32_t need = 0; need <= k * p + d * s + 1; ++need) {
                        compare(c, start, need);
                    }
                }
            }
        }
    }

    // Long runs of the same slot count, very uneven units, and full-capacity counts.
    for (const auto demand : std::array{1u, 8191u, 12288u, 24575u, 24576u, 24577u}) {
        compare({{}, 1, 24576}, {24576, 0}, demand);
        compare({{}, 24576, 1}, {0, 24576}, demand);
        compare({{}, 1, 12288}, {12288, 1}, demand);
        compare({{}, 12288, 1}, {1, 12288}, demand);
        compare({{}, 1, 157}, {84, 156}, demand);
        compare({{}, 151, 157}, {94, 66}, demand);
        compare({{}, 24, 40}, {524, 300}, demand);
        compare({{}, 40, 24}, {300, 524}, demand);
    }
}
