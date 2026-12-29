#include "check.hpp"

#include <limits>

int main() {
    using ttft::Architecture;
    constexpr auto arch = Architecture::stacked;
    const ttft::Simulator simulator;
    const auto one = simulator.simulate({ttft::max_prompt, ttft::max_prompt - 1, 0}, arch);
    test::check(one.executed_tokens == 1 && one.steps == 32);
    test::near(one.work.attention_flops, 32.0 * 4 * 4'096 * ttft::max_prompt);
    test::check(simulator.step_count({ttft::max_prompt}, arch) == 4'096);
    constexpr auto high = std::numeric_limits<std::uint32_t>::max();
    for (auto req : {ttft::Request{0}, ttft::Request{ttft::max_prompt + 1},
                     ttft::Request{58, 58}, ttft::Request{58, 32, 26},
                     ttft::Request{1, high, high}, ttft::Request{1, 0, high}}) {
        test::rejects([&] { (void)simulator.simulate(req, arch); });
    }
    test::rejects([&] { (void)simulator.simulate({1}, static_cast<Architecture>(33)); });
    test::rejects([&] { (void)simulator.expected_activity(0); });
    test::rejects([&] { (void)simulator.expected_activity(ttft::max_prompt + 1); });
    test::rejects([&] { (void)simulator.replay_activity({}); });
    const std::array<ttft::ExpertId, 1> incomplete{0};
    test::rejects([&] { (void)simulator.replay_activity(incomplete); });
    const std::array<ttft::ExpertId, 2> invalid{0, 128};
    test::rejects([&] { (void)simulator.replay_activity(invalid); });
    test::rejects([&] { (void)simulator.replay({1}, arch, {}); });
    test::rejects([&] { (void)simulator.replay({1}, arch, incomplete); });
    std::array<ttft::Step, 1> short_buffer;
    test::rejects([&] { (void)simulator.simulate({1}, arch, short_buffer); });
    const ttft::Simulator restricted(test::unit_config());
    const std::array<ttft::ExpertId, 2> bad_prefix{1, 0};
    test::rejects([&] { (void)restricted.replay({2, 1}, arch, bad_prefix, short_buffer); });
    test::check(short_buffer[0].tokens == 0);

    for (auto rate : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()}) {
        ttft::Config config;
        config.hardware.pcie_gbps = rate;
        test::rejects([&] { (void)ttft::Simulator(config); });
        config = {};
        config.zipf_exponent = rate;
        if (rate != 0) {
            test::rejects([&] { (void)ttft::Simulator(config); });
        }
    }
    auto config = test::unit_config();
    config.chunk_tokens = 1;
    config.hardware.nvme_gbps = std::numeric_limits<double>::min();
    test::rejects<std::overflow_error>([&] {
        (void)ttft::Simulator(config).simulate({10}, Architecture::naive);
    });
    for (auto value : {0U, high}) {
        config = {};
        config.chunk_tokens = value;
        test::rejects([&] { (void)ttft::Simulator(config); });
        for (auto member : {&ttft::Model::experts, &ttft::Model::layers, &ttft::Model::top_k}) {
            config = {};
            config.model.*member = value;
            test::rejects([&] { (void)ttft::Simulator(config); });
        }
    }
    config = {};
    config.model.ram_experts = high;
    test::rejects([&] { (void)ttft::Simulator(config); });
    config.model.vram_experts = high;
    test::rejects([&] { (void)ttft::Simulator(config); });
    config = {};
    config.model.expert_bytes = 0;
    test::rejects([&] { (void)ttft::Simulator(config); });
    config = {};
    config.model.layers = ttft::max_layers;
    config.chunk_tokens = 1;
    test::check(ttft::Simulator(config).step_count({ttft::max_prompt}, arch) ==
                ttft::max_layers * ttft::max_prompt);
}
