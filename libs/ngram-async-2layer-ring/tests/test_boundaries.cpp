#include "check.hpp"
#include <ngram/pipeline.hpp>

#include <limits>
#include <stdexcept>

using namespace ngram;

struct Immediate final : Pipeline {
    void read(ReadWork w) noexcept override { CHECK(w.done.signal()); }
    void stage(StageWork w) noexcept override { CHECK(w.done.signal()); }
    void compute(ComputeWork w) noexcept override { CHECK(w.done.signal()); }
};

int main() {
    SimBackend sim;
    for (std::size_t depth = 0; depth < 3; ++depth) {
        CHECK(test::throws<std::invalid_argument>([&] { TwoLayerPrefetchRing r(sim, depth, 1); }));
    }
    CHECK(test::throws<std::invalid_argument>([&] { TwoLayerPrefetchRing r(sim, 3, 0); }));
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    CHECK(test::throws<std::length_error>([&] { TwoLayerPrefetchRing r(sim, limit, 1); }));
    CHECK(test::throws<std::length_error>([&] { TwoLayerPrefetchRing r(sim, 3, limit); }));
    TwoLayerPrefetchRing ring(sim, 3, 1);
    CHECK(test::throws<std::out_of_range>([&] { (void)ring.slot(3); }));
    CHECK(test::throws<std::out_of_range>([&] { (void)ring.slot(limit); }));
    CHECK(!ring.discard(0) && !ring.try_stage(0) && !ring.try_consume(0));
    CHECK(ring.metrics().hit_rate() == 0 && ring.metrics().stall_fraction() == 0);
    CHECK(ring.metrics().buffer_utilization == 0);

    Immediate instant;
    constexpr auto last = std::numeric_limits<Layer>::max();
    CHECK(test::throws<std::invalid_argument>([&] { (void)run_pipeline(ring, instant, 0, 1, 3); }));
    CHECK(test::throws<std::invalid_argument>([&] { (void)run_pipeline(ring, instant, last, 2); }));
    CHECK(run_pipeline(ring, instant, last, 0).consumptions == 0);
    CHECK(run_pipeline(ring, instant, last, 1).consumptions == 1);
    CHECK(run_pipeline(ring, instant, last - 2, 3).consumptions == 3);
    auto read = ring.try_read(last).value();
    CHECK(test::throws<std::logic_error>([&] { ring.reset_metrics(); }));
    CHECK(test::throws<std::logic_error>([&] { (void)run_pipeline(ring, instant, 0, 1); }));
    CHECK(ring.skip_to(last) == 0);
    CHECK(read.done.signal());
    CHECK(ring.flush() == 1);
    ring.reset_metrics();
    CHECK(ring.metrics().consumptions == 0 && ring.metrics().discarded == 0);
}
