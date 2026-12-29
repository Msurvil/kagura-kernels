#include "check.hpp"
#include "pe_tile/splitter.hpp"

#include <algorithm>
#include <array>

namespace test {

struct Result {
    double makespan;
    double tail;
};

Result simulate(std::size_t rows, double ratio, bool guided) {
    pe_tile::HeteroTileSplitter plan(rows, 16, {2, 2, ratio});
    std::array<double, 4> finish{};
    if (!guided) {
        for (std::size_t i = 0; i < finish.size(); ++i) {
            finish[i] = static_cast<double>(plan.static_tile(i).rows) / (i < 2 ? ratio : 1.0);
        }
    } else {
        // Discrete-event clock: the first free worker steals the next tile.
        for (;;) {
            const auto first = std::min_element(finish.begin(), finish.end());
            const auto i = static_cast<std::size_t>(first - finish.begin());
            const auto tile = plan.claim(i);
            if (tile.empty()) {
                break;
            }
            *first += static_cast<double>(tile.rows) / (i < 2 ? ratio : 1.0);
        }
    }
    const auto bounds = std::minmax_element(finish.begin(), finish.end());
    return {*bounds.second, *bounds.second - *bounds.first};
}

} // namespace test

int main() {
    for (std::size_t rows : {2304, 5120}) {
        const auto uniform = test::simulate(rows, 1.0, false);
        CHECK(uniform.makespan == static_cast<double>(rows) / 4.0);
        CHECK(uniform.tail == 0.0);
        for (double r : {1.0, 1.5, 2.0, 2.5}) {
            // E processes 1 row/us. Uniform makespan always equals its E load.
            const double ideal = static_cast<double>(rows) / (2.0 * r + 2.0);
            CHECK(test::close(ideal / uniform.makespan, 2.0 / (r + 1.0)));
            for (bool guided : {false, true}) {
                const auto result = test::simulate(rows, r, guided);
                CHECK(result.makespan >= ideal - 1e-10);
                CHECK(result.makespan <= ideal + 16.0);
                CHECK(result.tail <= 16.0 + 1e-10);
                if (r > 1.0) {
                    CHECK(result.makespan < uniform.makespan);
                } else {
                    CHECK(test::close(result.makespan, uniform.makespan));
                }
            }
        }
    }
}
