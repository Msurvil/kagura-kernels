#include "check.hpp"
#include "ddr5/tuner.hpp"

#include <algorithm>
#include <numeric>
#include <random>

using namespace ddr5;

namespace {

void verify(const Kernel& kernel, Checksum expected) {
    CHECK(kernel.reference() == expected);
    const PrefetchSweepConfig grid;
    for (auto hint : grid.hints) {
        for (auto distance : grid.distances) {
            const Prefetch p{hint, distance};
            CHECK(kernel.run(p, Backend::scalar) == expected);
            CHECK(kernel.run(p) == expected);
        }
    }
}

} // namespace

int main() {
    // Offset both inputs and force a partial final cache line and a partial gather.
    constexpr std::size_t lines = 2051;
    constexpr auto n = lines * words_per_line - 3;
    std::vector<Word> a(n + 1), b(n + 3);
    std::mt19937 random(5217);
    for (auto& word : a) word = static_cast<Word>(random());
    for (auto& word : b) word = static_cast<Word>(random());
    const auto x = Words{a}.subspan(1);
    const auto y = Words{b}.subspan(3);
    Checksum sum = 0, product = 0, column = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += x[i];
        product += Checksum{x[i]} * y[i];
        if (i % words_per_line == 0) column += x[i];
    }
    CHECK(Kernel::stream(x).lines_touched() == lines);
    CHECK(Kernel::dot(x, y).lines_touched() == 2 * lines);
    verify(Kernel::stream(x), sum);
    verify(Kernel::dot(x, y), product);
    for (auto width : {1u, 3u, 16u, 73u, 2048u}) {
        const auto kernel = Kernel::columns(x, width);
        CHECK(kernel.lines_touched() == lines);
        verify(kernel, column);
    }

    std::vector<Word> table(lines);
    std::iota(table.begin(), table.end(), Word{0});
    std::shuffle(table.begin(), table.end(), random);
    verify(Kernel::indirect(x, table), column);
    for (auto& line : table) line %= 23;
    Checksum subset = 0;
    for (auto index : table) subset += x[index * words_per_line];
    auto lookup = Kernel::indirect(x, table);
    CHECK(lookup.lines_touched() == table.size());
    verify(lookup, subset);

    // Full-width unsigned products and overflow in the 64-bit accumulator.
    std::fill(a.begin(), a.end(), ~Word{0});
    verify(Kernel::dot(a, a), Checksum{~Word{0}} * ~Word{0} * a.size());
    std::printf("dispatch %s\n", avx2_available() ? "avx2" : "scalar");
}
