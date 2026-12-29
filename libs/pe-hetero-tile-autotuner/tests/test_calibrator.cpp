#include "check.hpp"
#include "pe_tile/calibrator.hpp"

#include <array>
#include <limits>

int main() {
    using pe_tile::WorkerCalibrator;
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    for (double alpha : {-1.0, 0.0, 1.01, nan, inf}) {
        CHECK(test::rejects([&] { WorkerCalibrator invalid(alpha); }));
    }
    WorkerCalibrator rate(0.25);
    CHECK(rate.rows_per_us() == 0.0);
    CHECK(rate.observe(100, 10.0));
    CHECK(rate.rows_per_us() == 10.0);
    CHECK(rate.observe(36, 2.0));
    CHECK(rate.rows_per_us() == 12.0);
    CHECK(!rate.observe(0, 1.0));
    for (double time : {-1.0, 0.0, inf, nan, std::numeric_limits<double>::denorm_min()}) {
        CHECK(!rate.observe(1000, time));
        CHECK(rate.rows_per_us() == 12.0);
    }
    CHECK(test::rejects([&] { rate.probe(0); }));

    std::array<WorkerCalibrator, 5> workers{};
    std::array<std::size_t, 5> slots{};
    CHECK(test::rejects([&] { (void)pe_tile::classify(workers, slots); }));
    CHECK(test::rejects([&] { (void)pe_tile::classify({}, slots); }));
    CHECK(test::rejects([&] { (void)pe_tile::classify(workers, {}); }));
    CHECK(test::rejects([&] { (void)pe_tile::classify(workers, slots, nan); }));
    constexpr std::array<std::size_t, 5> observations{9, 21, 11, 19, 20};
    for (std::size_t i = 0; i < workers.size(); ++i) {
        CHECK(workers[i].observe(observations[i], 1.0));
    }
    auto team = pe_tile::classify(workers, slots);
    CHECK(team.p_workers == 3 && team.e_workers == 2);
    CHECK(test::close(team.ratio, 2.0));
    constexpr std::array<std::size_t, 5> expected{3, 0, 4, 1, 2};
    CHECK(slots == expected);

    // Resample after the first worker speeds up.
    CHECK(workers[0].observe(53, 1.0));
    team = pe_tile::classify(workers, slots);
    CHECK(team.p_workers == 4 && slots[0] == 0 && slots[2] == 4);
    CHECK(test::close(team.ratio, 20.0 / 11.0));

    for (auto& worker : workers) {
        worker = WorkerCalibrator(1.0);
        CHECK(worker.observe(10, 1.0));
    }
    for (std::size_t first : {10, 11, 100}) {
        CHECK(workers[0].observe(first, 1.0));
        team = pe_tile::classify(workers, slots);
        CHECK(team.p_workers == (first == 100 ? 1u : 5u));
        CHECK(team.ratio == (first == 100 ? 4.0 : 1.0));
        for (std::size_t i = 0; i < slots.size(); ++i) {
            CHECK(slots[i] == i);
        }
    }

    WorkerCalibrator local;
    CHECK(local.probe() > 0.0);
    CHECK(std::isfinite(local.probe(2)));
}
