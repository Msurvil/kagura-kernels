#include "grpo/advantage.hpp"
#include "grpo/process.hpp"
#include "grpo/reward.hpp"
#include "test.hpp"

#include <array>
#include <atomic>
#include <latch>
#include <thread>

using namespace std::chrono_literals;

namespace {

// Hold the first three workers until all have entered. Each invocation
// returns its input index to expose any completion-order mixup.
class Probe final : public grpo::ProcessRunner {
public:
    mutable std::atomic<int> active{0};
    mutable std::atomic<int> calls{0};
    mutable std::latch first_wave{3};

private:
    grpo::ProcessResult execute(const grpo::ProcessSpec& spec) const override {
        CHECK(++active <= 3);
        if (++calls <= 3) {
            first_wave.arrive_and_wait();
        }
        const auto index = std::stoi(spec.arguments.at(0));
        std::this_thread::sleep_for(index % 2 ? 50us : 250us);
        --active;
        return {grpo::ProcessStatus::exited, index};
    }
};

using Group = std::array<double, 16>;

Group evaluate(std::span<const grpo::ProcessResult> tests) {
    const grpo::CodeRewardEvaluator evaluator;
    Group group{};
    for (std::size_t i = 0; i < group.size(); ++i) {
        grpo::Evaluation input;
        input.compiled = true;
        input.warning_free = i % 3 != 0;
        input.sanitizer_clean = i % 5 != 0;
        input.runtime_budget = 12ms;
        for (const auto& result : tests.subspan(i * 4, 4)) {
            ++input.total;
            input.passed += result.passed();
            input.timed_out |= result.status == grpo::ProcessStatus::timed_out;
            input.runtime += result.elapsed;
        }
        group[i] = evaluator.evaluate(input).value();
    }
    grpo::normalize_advantages(group, group);
    return group;
}

} // namespace

int main() {
    std::array<grpo::ProcessSpec, 64> jobs;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        jobs[i] = {"probe", {std::to_string(i)}};
    }
    const Probe probe;
    const auto indices = probe.run_batch(jobs, 3);
    CHECK(probe.calls == 64 && probe.active == 0);
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        CHECK(indices[i].code == static_cast<std::int64_t>(i));
    }

    const grpo::MockProcessRunner runner({
        {"ok", {0, 2ms}}, {"fail", {1, 3ms}}, {"long", {0, 10ms}}
    });
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        jobs[i] = {i % 7 == 0 ? "long" : i % 3 == 0 ? "fail" : "ok", {}, 5ms};
    }
    const auto reference = runner.run_batch(jobs, 1);
    const auto advantages = evaluate(reference);
    CHECK(advantages[0] != advantages[1]);
    std::vector<std::jthread> threads;
    for (const auto workers : {2u, 3u, 6u}) {
        threads.emplace_back([&, workers] {
            for (int round = 0; round < 8; ++round) {
                const auto results = runner.run_batch(jobs, workers);
                for (std::size_t i = 0; i < jobs.size(); ++i) {
                    CHECK(results[i].status == reference[i].status);
                    CHECK(results[i].code == reference[i].code);
                    CHECK(results[i].elapsed == reference[i].elapsed);
                }
                CHECK(evaluate(results) == advantages);
            }
        });
    }
}
