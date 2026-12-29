#include "check.hpp"
#include "nvme_telemetry/analysis.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

using namespace nvme_telemetry;

int main() {
    LatencyHistogram histogram;
    CHECK(histogram.count() == 0 && histogram.stats() == LatencyStats{});
    CHECK(histogram.percentile(1) == 0);
    test::expect_throw<std::out_of_range>([&] { (void)histogram.percentile(0); });
    test::expect_throw<std::out_of_range>([&] { (void)histogram.percentile(1001); });
    for (unsigned i = 0; i < 256; ++i) histogram.add(i);
    CHECK(histogram.count() == 256);
    constexpr LatencyStats exact{127, 230, 253, 255, 127.5};
    CHECK(histogram.stats() == exact);

    LatencyHistogram edges;
    edges.add(256);
    edges.add(512);
    edges.add(test::limit);
    edges.add(test::limit);
    CHECK(edges.percentile(250) == 257);
    CHECK(edges.percentile(500) == 515);
    CHECK(edges.percentile(501) == test::limit);
    CHECK(edges.percentile(1000) == test::limit);
    CHECK(test::close(edges.stats().mean_ns, 0x1p63));

    // Compare each rank against sorted raw values across all exponents.
    LatencyHistogram wide;
    std::vector<std::uint64_t> values;
    for (unsigned exponent = 0; exponent < 64; ++exponent) {
        const auto base = std::uint64_t{1} << exponent;
        values.push_back(base - 1);
        values.push_back(base);
        values.push_back(base + 1);
        for (unsigned i = 0; i < 128; ++i) values.push_back(base + (base / 128) * i);
    }
    values.push_back(test::limit);
    for (const auto value : values) wide.add(value);
    std::sort(values.begin(), values.end());
    std::uint64_t previous = 0;
    for (unsigned p = 1; p <= 1000; ++p) {
        const auto actual = wide.percentile(p);
        const auto truth = values[(values.size() * p + 999) / 1000 - 1];
        CHECK(actual >= previous && actual >= truth);
        CHECK(actual - truth <= truth / 128);
        previous = actual;
    }
}
