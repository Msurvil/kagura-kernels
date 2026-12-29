#include "check.hpp"
#include "rdtscp_prof/histogram.hpp"

#include <cmath>
#include <limits>

namespace {
constexpr auto largest = std::numeric_limits<std::uint64_t>::max();

void check_midpoint(std::uint64_t sample) {
    rdtscp_prof::HdrHistogram hist;
    CHECK(hist.record(0));
    CHECK(hist.record(sample));
    CHECK(hist.record(largest));
    const auto estimate = hist.percentile(50);
    if (sample < 128) {
        CHECK(estimate == sample);
    } else {
        const double error = std::abs(static_cast<double>(estimate) /
                                      static_cast<double>(sample) - 1.0);
        CHECK(error < 0.01);
    }
}
} // namespace

int main() {
    rdtscp_prof::HdrHistogram hist;
    CHECK(hist.count() == 0 && hist.total() == 0 && hist.max() == 0);
    CHECK(hist.percentile(0) == 0 && hist.percentile(99) == 0);
    for (std::uint64_t n = 0; n < 128; ++n) {
        ::check_midpoint(n);
    }
    for (unsigned shift = 1; shift <= 57; ++shift) {
        for (std::uint64_t prefix = 64; prefix < 128; ++prefix) {
            ::check_midpoint(prefix << shift);
            ::check_midpoint(((prefix + 1) << shift) - 1);
        }
    }
    CHECK(hist.record(10'000'000'000ULL));
    CHECK(hist.percentile(50) == 10'000'000'000ULL);
    CHECK(hist.record(largest));
    CHECK(hist.percentile(0) == 10'000'000'000ULL);
    CHECK(hist.percentile(100) == largest && hist.percentile(101) == largest);
    CHECK(hist.max() == largest);
    CHECK(hist.total() > 0x1p64);
}
