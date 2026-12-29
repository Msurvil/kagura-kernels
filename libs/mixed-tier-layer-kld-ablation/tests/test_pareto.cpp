#include "test_common.hpp"

using namespace mixed_tier_layer_kld;

int main() {
    const AblationTable known({
        LayerRecord{0, {{"High", Measurement{0.0, 0.0, 0.0, 10}},
                       {"Low", Measurement{10.0, 0.0, 0.0, 1}}}},
        LayerRecord{1, {{"High", Measurement{0.0, 0.0, 0.0, 10}},
                       {"Low", Measurement{10.0, 0.0, 0.0, 1}}}},
    });
    const auto known_frontier = exact_pareto_frontier(known);
    require(known_frontier.size() == 3U, "two binary layers should have three non-dominated points");
    require(known_frontier[0].total_bytes == 2U && close_enough(known_frontier[0].total_kld, 20.0),
            "minimum footprint point should be exact");
    require(known_frontier[1].total_bytes == 11U && close_enough(known_frontier[1].total_kld, 10.0),
            "middle footprint point should be exact");
    require(known_frontier[2].total_bytes == 20U && close_enough(known_frontier[2].total_kld, 0.0),
            "maximum footprint point should be exact");
    const auto table = make_small_table();
    const auto frontier = exact_pareto_frontier(table);
    require(!frontier.empty(), "frontier should not be empty");
    for (std::size_t index = 1; index < frontier.size(); ++index) {
        require(frontier[index - 1].total_bytes < frontier[index].total_bytes,
                "frontier bytes should be strictly increasing");
        require(frontier[index - 1].total_kld > frontier[index].total_kld,
                "frontier KLD should strictly decrease with bytes");
    }
    const auto bounded = exact_pareto_frontier(table, 1, 180);
    require(!bounded.empty(), "bounded frontier should retain feasible points");
    for (const auto& point : bounded) {
        require(point.total_bytes <= 180U, "bounded frontier exceeded budget");
    }
    const auto greedy = greedy_marginal_kl_per_gib(table, 150);
    require(greedy.configuration.total_bytes <= table.layer_count() * 100U,
            "greedy result should have a finite footprint");
    return 0;
}
