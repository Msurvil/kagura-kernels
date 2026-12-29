#include "check.hpp"

int main() {
    auto config = test::unit_config();
    const ttft::Simulator certain(config);
    test::near(certain.expected_activity(1).nonresident_singletons, 1);
    test::near(certain.expected_activity(2).nonresident_singletons, 0);
    test::near(certain.expected_activity(ttft::max_prompt).unique(), 1);

    config.model = {1, 4, 2, 1, 1, 1, 1, 2};
    const ttft::Simulator uniform(config);
    const auto two = uniform.expected_activity(1);
    test::near(two.unique(), 1.75);
    test::near(two.vram, 7.0 / 16);
    test::near(two.ram, 14.0 / 16);
    test::near(two.nvme, 7.0 / 16);
    test::near(two.nonresident_singletons, 3.0 * 2 * 0.25 * 0.75);
    for (auto n : ttft::prompt_sweep) {
        test::near(uniform.expected_activity(n).unique(), 4 * (1 - std::pow(0.75, 2 * n)));
    }

    config.zipf_exponent = 1;
    const ttft::Simulator zipf(config);
    const auto ranked = zipf.expected_activity(1);
    // Normalized probabilities for ranks 1 through 4 are 12, 6, 4, 3 over 25.
    test::near(ranked.vram, 1 - 13.0 * 13 / 625);
    test::near(ranked.ram, 2 - (19.0 * 19 + 21.0 * 21) / 625);
    test::near(ranked.nvme, 1 - 22.0 * 22 / 625);
    test::check(ranked.unique() < two.unique());

    config.zipf_exponent = 60;
    const auto rare = ttft::Simulator(config).expected_activity(2);
    test::check(rare.nvme > 0);
    test::near(rare.nvme / std::pow(4.0, -60), 4);
    config.zipf_exponent = 0;
    config.model.experts = ttft::max_experts;
    config.model.top_k = ttft::max_experts;
    const auto saturated = ttft::Simulator(config).expected_activity(ttft::max_prompt);
    test::near(saturated.unique(), ttft::max_experts);
    test::near(saturated.nonresident_singletons, 0);

    ttft::Config single_draw;
    single_draw.model.top_k = 1;
    for (auto resident : {0U, 16U}) {
        single_draw.model.vram_experts = resident;
        const auto result = ttft::Simulator(single_draw).simulate({1}, ttft::Architecture::stacked);
        test::check(result.work.h2d_bytes == 0);
        test::check(result.work.gpu_flops >= result.work.attention_flops);
    }
}
