#include "check.hpp"
#include "draft_overlap/model.hpp"

#include <limits>
#include <stdexcept>

int main() {
    using draft_overlap::Costs;
    using draft_overlap::LayerModel;
    using draft_overlap::MissDistribution;
    using Invalid = std::invalid_argument;
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const LayerModel model(4);
    for (double x : {-1e-12, 1.0000001, infinity, -infinity, nan}) {
        test::throws<Invalid>([&] { (void)model.binomial(x); });
        test::throws<Invalid>([&] { (void)model.frontier(x); });
        test::throws<Invalid>([&] { MissDistribution::simulate(4, x, 100, 1); });
    }
    for (double Costs::*field : {&Costs::gpu_launch_us, &Costs::gpu_per_hit_us,
                                &Costs::wddm_launch_us, &Costs::wddm_sync_us,
                                &Costs::doorbell_us, &Costs::vnni_per_miss_us,
                                &Costs::h2d_setup_us, &Costs::h2d_per_miss_us}) {
        for (double x : {-1.0, infinity, nan}) {
            Costs c;
            c.*field = x;
            test::throws<Invalid>([&] { (void)LayerModel(4, c); });
        }
    }
    Costs invalid;
    invalid.cpu_threads = 0;
    test::throws<Invalid>([&] { (void)LayerModel(4, invalid); });
    invalid.cpu_threads = 1;
    invalid.gpu_per_hit_us = std::numeric_limits<double>::max();
    test::throws<std::overflow_error>([&] { (void)LayerModel(4, invalid); });
    constexpr auto too_many = draft_overlap::max_active + 1;
    test::throws<Invalid>([] { (void)LayerModel(too_many); });
    test::throws<Invalid>([] { MissDistribution::binomial(too_many, 0.0); });
    test::throws<Invalid>([] { MissDistribution::simulate(too_many, 0.5, 1, 1); });
    test::throws<Invalid>([] { MissDistribution::simulate(4, 0.5, 0, 1); });
    test::throws<Invalid>([] { MissDistribution::empirical({}); });
    test::throws<Invalid>([] { MissDistribution::empirical(std::array<std::uint64_t, 3>{}); });
    test::throws<Invalid>([] {
        MissDistribution::empirical(std::array<std::uint64_t, too_many + 1>{1});
    });
    test::throws<Invalid>([&] { (void)model.evaluate(MissDistribution::binomial(2, 1.0)); });
    test::throws<std::out_of_range>([&] { (void)model.layer(5); });

    const LayerModel empty(0);
    test::near(empty.layer(0).serial_us(), 0.0);
    test::near(empty.binomial(0.4).speedup(), 1.0);
    test::near(empty.frontier().strict_hit_rate, 0.0);
    test::require(empty.evaluate(MissDistribution::simulate(0, 0.25, 10, 1)).fully_hidden);
    Costs zero;
    zero.gpu_launch_us = zero.gpu_per_hit_us = 0.0;
    const LayerModel only_cpu(4, zero);
    test::near(only_cpu.frontier().tolerance_hit_rate, 1.0);
    test::near(only_cpu.frontier().balance_hit_rate, 1.0);
    zero.doorbell_us = zero.vnni_per_miss_us = zero.h2d_setup_us = zero.h2d_per_miss_us = 0.0;
    const LayerModel idle(4, zero);
    test::near(idle.binomial(0.25).speedup(), 1.0);
    test::near(idle.frontier().strict_hit_rate, 0.0);
    test::require(idle.frontier().min_gpu_hits == 0);
    test::require(idle.binomial(0.0).fully_hidden);
}
