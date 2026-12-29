#include "test.hpp"

#include <array>

using namespace parity;
int main() {
    std::array<float, 2> baseline{}, scratch{};
    const std::array<std::size_t, 2> counts{1, 3};
    auto run = [](std::span<float> out, std::size_t n) {
        out[0] = 1;
        out[1] = n == 1 ? 0.f : -0.f;
    };
    const auto changed = check_repeatability(baseline, scratch, counts, 3, run);
    CHECK(!changed.bit_exact && changed.runs == 6);
    CHECK(changed.first_thread_count == 3 && changed.first_index == 1);
    CHECK(changed.first_iteration == 0 && changed.expected_bits == 0);
    CHECK(changed.observed_bits == 0x80000000u);
    int calls = 0;
    auto glitch = check_repeatability(baseline, scratch, counts, 3, [&](auto out, auto) {
        out[0] = ++calls == 2 ? 1 : 0;
    });
    CHECK(!glitch.bit_exact && glitch.first_iteration == 1 && glitch.runs == 6);
    auto exact = check_repeatability(baseline, scratch, counts, 2, [](auto out, auto) {
        out[0] = 1.f;
        out[1] = 0.f;
    });
    CHECK(exact.bit_exact && exact.runs == 4);
    CHECK(test::rejects([&] { check_repeatability(baseline, baseline, counts, 2, run); }));
    CHECK(test::rejects([&] { check_repeatability(baseline, scratch, counts, 1, run); }));
    CHECK(test::rejects([&] { check_repeatability(baseline, scratch, {}, 2, run); }));
    const std::array<std::size_t, 1> invalid{0};
    CHECK(test::rejects([&] { check_repeatability(baseline, scratch, invalid, 2, run); }));

    DeterminismGate gate;
    const auto k = Kernel::int8;
    gate.set(k, {.cosine_floor = 0.9, .max_abs_ceiling = .125, .overlap_floor = .5});
    CHECK(gate.get(Kernel::fp32).cosine_floor == 0.99);
    ParityMetrics m = evaluate(baseline, scratch, 1);
    m.cosine = .9;
    m.max_abs_err = .125;
    m.top_k_overlap = .5;
    CHECK(gate.assess(k, m, exact).passed());
    CHECK(!gate.assess(k, m, {}).passed());
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    m = evaluate(std::array{0.f, 1.f, 2.f, 3.f}, std::array{inf, nan, 3.f, 0.f}, 1);
    const auto report = gate.assess(k, m, changed);
    CHECK(!report.passed() && report.failures().size() == 5);
    CHECK(report.failures()[0].check == Check::nonfinite_values);
    CHECK(report.failures()[0].observed == 2);
    CHECK(report.failures()[2].check == Check::max_abs && report.failures()[2].limit == .125);
    CHECK(report.failures()[4].check == Check::repeatability);
    CHECK(report.repeatability.first_index == 1 && report.metrics.inf_count == 1);
    gate.set(k, {.cosine_floor = -1, .overlap_floor = 0, .strict_finite = false,
                 .require_bit_exact = false});
    CHECK(gate.assess(k, m, changed).passed());
    CHECK(!gate.assess(k, {}, exact).passed());
    m.max_abs_err = nan;
    CHECK(!gate.assess(k, m, exact).passed());
    CHECK(test::rejects([&] { gate.set(k, {.cosine_floor = nan}); }));
    CHECK(test::rejects([&] { gate.set(k, {.max_abs_ceiling = -1}); }));
    CHECK(test::rejects([&] { gate.set(k, {.overlap_floor = 1.1}); }));
}
