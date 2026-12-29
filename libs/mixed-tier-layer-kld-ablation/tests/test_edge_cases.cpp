#include "test_common.hpp"

using namespace mixed_tier_layer_kld;

int main() {
    const AblationTable empty;
    require(validate_table(empty).ok, "empty tables are valid inputs");
    const auto frontier = exact_pareto_frontier(empty);
    require(frontier.size() == 1U && frontier.front().total_bytes == 0U,
            "empty frontier should contain the zero configuration");
    const auto ranking = rank_sensitivity({}, 0);
    require(ranking.order.empty(), "zero-layer ranking should be empty");
    bool threw = false;
    try {
        exact_pareto_frontier(make_small_table(), 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "zero byte quantum should be rejected");
    return 0;
}
