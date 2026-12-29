#include "grpo/process.hpp"
#include "test.hpp"

#include <array>

using namespace std::chrono_literals;

int main() {
    using enum grpo::ProcessStatus;
    const grpo::MockProcessRunner runner({
        {"pass", {0, 20ms}}, {"fail", {7, 5ms}}, {"slow", {0, 20ms + 1ns}}
    });
    const std::array jobs{
        grpo::ProcessSpec{"pass", {"one", "two"}, 20ms},
        grpo::ProcessSpec{"slow", {}, 20ms},
        grpo::ProcessSpec{"missing", {}, 1ms},
        grpo::ProcessSpec{"fail", {}, 10ms}
    };
    const auto results = runner.run_batch(jobs, 10);
    CHECK(results.size() == jobs.size());
    CHECK(results[0].passed() && results[0].elapsed == 20ms);
    CHECK(results[1].status == timed_out && !results[1].passed() && results[1].elapsed == 20ms);
    CHECK(results[2].status == launch_failed && results[2].error == std::errc::no_such_file_or_directory);
    CHECK(results[3].status == exited && !results[3].passed() && results[3].code == 7);
    CHECK(runner.run_batch({}, 1).empty());
    CHECK(test::invalid([&] { (void)runner.run_batch(jobs, 0); }));
    CHECK(test::invalid([] { grpo::MockProcessRunner invalid({{"x", {0, -1ns}}}); }));

    grpo::ProcessSpec spec;
    const auto run = [&] { (void)runner.run(spec); };
    CHECK(test::invalid(run));
    const std::string with_nul("a\0b", 3);
    spec.executable = with_nul;
    CHECK(test::invalid(run));
    spec.executable = "pass";
    spec.arguments = {with_nul};
    CHECK(test::invalid(run));
    spec.arguments.clear();
    for (const auto timeout : {0ms, -1ms, 4294967295ms, std::chrono::milliseconds::max()}) {
        spec.timeout = timeout;
        CHECK(test::invalid(run));
    }
    spec.timeout = 4294967294ms;
    CHECK(runner.run(spec).passed());
    auto invalid_jobs = jobs;
    invalid_jobs[1].timeout = 0ms;
    CHECK(test::invalid([&] { (void)runner.run_batch(invalid_jobs, 2); }));
}
