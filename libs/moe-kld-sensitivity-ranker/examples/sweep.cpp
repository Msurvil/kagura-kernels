// SPDX-License-Identifier: MIT
#include <moe_kld/ranker.hpp>

#include <array>
#include <charconv>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    using namespace moe_kld;
    constexpr std::uint64_t mib = 1ULL << 20;
    const Problem p{
        {{14, 10, 7, 4, 3, 2}, {9, 8, 6, 6, 5, 4}, {18, 9, 3, 2, 1, 1}},
        {0.3, 0.04, 1.1}, 9 * mib, 6 * mib, 78 * mib, 2};
    constexpr std::array<Weights, 7> weights{{
        {0, 1}, {0.1, 1}, {0.25, 1}, {0.5, 1}, {1, 1}, {4, 1}, {1, 0}}};
    const auto points = sweep_pareto_frontier(p, weights);
    if (argc == 1) {
        std::cout << "index,w_qual,w_speed,expected_kld_saved,vram_hit_pct,vram_bytes\n";
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto& [w, a] = points[i];
            std::cout << i << ',' << w.w_qual << ',' << w.w_speed << ','
                      << a.expected_kld_saved << ',' << 100 * a.mean_vram_hit << ','
                      << a.bytes_used << '\n';
        }
        return 0;
    }
    std::size_t index = 0;
    const std::string_view arg(argv[1]);
    const auto end = arg.data() + arg.size();
    const auto parsed = std::from_chars(arg.data(), end, index);
    if (argc != 2 || parsed.ec != std::errc{} || parsed.ptr != end || index >= points.size()) {
        std::cerr << "Usage: sweep_kld_ranker [point-index]\n";
        return 1;
    }
    write_slot_csv(std::cout, p, points[index].allocation);
}
