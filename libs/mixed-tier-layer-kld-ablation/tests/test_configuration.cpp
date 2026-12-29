#include "test_common.hpp"

using namespace mixed_tier_layer_kld;

int main() {
    const auto table = make_small_table();
    const std::vector<std::size_t> indices{0, 1, 2};
    const auto configuration = evaluate_configuration(table, indices);
    require(configuration.total_bytes == 100U + 70U + 50U, "bytes should add across layers");
    require(close_enough(configuration.total_kld, 0.01 + 0.04 + 0.10), "KLD should add across layers");
    const std::vector<std::size_t> subset_layers{1};
    const std::vector<std::size_t> subset_options{2};
    const auto subset = evaluate_subset(table, subset_layers, subset_options);
    require(subset.option_indices == std::vector<std::size_t>({0, 2, 0}),
            "subset evaluation should retain the baseline elsewhere");
    require(subset.total_bytes == 100U + 40U + 120U, "subset bytes should include the baseline");
    bool threw = false;
    try {
        evaluate_configuration(table, std::vector<std::size_t>{0, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "short assignments should be rejected");
    return 0;
}
