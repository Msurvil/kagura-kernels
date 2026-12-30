#include "check.hpp"
#include "gkca/search.hpp"

#include <array>
#include <cmath>
#include <limits>

namespace test {

constexpr unsigned rows = 7, width = 25;
using Trace = std::array<unsigned, rows * width>;

// Recompute the score from the definition, independent of the split integer mean.
Trace replay(std::uint32_t seed, gkca::Cost scale) {
    constexpr std::uint32_t m[]{1,2,3,4,5,6,7}, n[]{1,2,3,4,5};
    const gkca::Grid grid(m, n, n);
    gkca::Arm arms[rows];
    gkca::Search search(grid, grid.size(), gkca::Bandit{arms, seed, scale});
    Trace trace{};
    unsigned pulls[rows]{};
    long double sums[rows]{};
    for (unsigned t = 0; t < grid.size(); ++t) {
        const auto point = search.next();
        CHECK(point);
        const unsigned row = point->tile_m - 1;
        if (t < rows) {
            CHECK(pulls[row] == 0);
        } else {
            unsigned expected = rows;
            long double lowest = std::numeric_limits<long double>::max();
            const auto log_term = std::ceil(std::log2(t + 1.0L));
            for (unsigned i = 0; i < rows; ++i) {
                if (pulls[i] == width) {
                    continue;
                }
                const auto mean = std::floor(65536 * sums[i] / pulls[i]);
                const auto radius = std::floor(65536 * std::sqrt(log_term / pulls[i]));
                const auto score = mean - scale * radius;
                if (score < lowest) {
                    lowest = score;
                    expected = i;
                }
            }
            CHECK(row == expected);
        }
        trace[t] = row * width + (point->tile_n - 1) * 5 + point->unroll - 1;
        const auto loss = std::numeric_limits<gkca::Cost>::max() - trace[t] * 97;
        ++pulls[row];
        sums[row] += loss;
        CHECK(search.observe(loss));
    }
    return trace;
}

} // namespace test

int main() {
    for (const auto scale : {0u, 2000u, 0xffffffffu}) {
        const auto trace = test::replay(17, scale);
        CHECK(trace == test::replay(17, scale));
        CHECK(trace != test::replay(18, scale));
    }
    return 0;
}
