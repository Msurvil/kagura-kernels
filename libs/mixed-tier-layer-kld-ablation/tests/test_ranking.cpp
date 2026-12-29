#include "test_common.hpp"

using namespace mixed_tier_layer_kld;

int main() {
    const std::vector<PromptSensitivity> prompts{
        PromptSensitivity{{0.9, 0.2, 0.1}, {{0, 1, 0.1}}},
        PromptSensitivity{{0.8, 0.3, 0.2}, {{0, 2, 0.05}}}};
    const auto ranking = rank_sensitivity(prompts, 3);
    require(ranking.order.front() == 0U, "layer zero should rank first");
    require(ranking.prompt_orders.size() == 2U, "one order per prompt is required");
    require(ranking.mean_spearman > 0.9, "stable prompts should have high Spearman agreement");
    require(ranking.mean_kendall > 0.9, "stable prompts should have high Kendall agreement");
    return 0;
}
