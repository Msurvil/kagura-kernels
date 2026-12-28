// SPDX-License-Identifier: MIT
#include <lockfree_spsc_telemetry/hdr_histogram.hpp>
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using telemetry::HdrHistogram;
using Value = std::uint64_t;
constexpr Value largest = (std::numeric_limits<Value>::max)();

static void check_distribution(unsigned digits, Value subdivisions) {
    constexpr Value high = 1'000'000'000;
    HdrHistogram h(1, high, digits);
    std::vector<Value> exact;

    // Generate both extremes of every bucket independently of the bit scan.
    // Include interior values drawn at each scale and a high-end partial bucket.
    std::mt19937_64 random(715);
    for (Value start = 1; start <= high; start *= 2) {
        const auto step = (std::max)(Value{1}, start / subdivisions);
        const auto last = (std::min)(high, start * 2 - 1);
        for (Value x = start; x <= last; x += step) {
            exact.push_back(x);
            exact.push_back((std::min)(x + step - 1, last));
        }
        for (int i = 0; i < 100; ++i) {
            exact.push_back(start + random() % (last - start + 1));
        }
    }
    std::shuffle(exact.begin(), exact.end(), random);
    for (const auto x : exact) {
        CHECK(h.record(x));
    }
    std::sort(exact.begin(), exact.end());
    CHECK(h.count() == exact.size());
    CHECK(h.min() == 1 && h.max() == high);

    const auto check_bound = [subdivisions](Value got, Value expected) {
        const auto error = got < expected ? expected - got : got - expected;
        CHECK(error * 2 * subdivisions <= expected);
        if (expected < 2 * subdivisions) {
            CHECK(got == expected);
        }
    };
    // Test an interior q for every attainable rank, avoiding rounding at ties.
    Value previous = 0;
    for (std::size_t i = 0; i < exact.size(); ++i) {
        const double q = (static_cast<double>(i) + 0.5) / static_cast<double>(exact.size());
        const auto got = h.quantile(q);
        CHECK(previous <= got);
        check_bound(got, exact[i]);
        previous = got;
    }
    for (std::size_t k = 1; k <= 1000; ++k) {
        const auto rank = (exact.size() * k + 999) / 1000;
        check_bound(h.quantile(static_cast<double>(k) / 1000), exact[rank - 1]);
    }
}

static void check_summary() {
    HdrHistogram h;
    CHECK(h.count() == 0 && h.min() == 0 && h.max() == 0);
    CHECK(h.quantile(0.99) == 0 && h.mean() == 0);
    for (Value i = 1; i <= 1000; ++i) {
        CHECK(h.record(i));
    }
    CHECK(h.quantile(0.0) == 1 && h.quantile(1.0) == 1000);
    CHECK(h.quantile(0.07) == 70);
    CHECK(h.quantile(0.9991) == 1000);
    CHECK(h.to_json() == R"({"count":1000,"min":1,"max":1000,"mean":500.5,"p50":500,"p90":900,"p95":950,"p99":990,"p99.9":999,"clamped_low":0,"clamped_high":0})");
    CHECK(h.to_text() == "count=1000 min=1 max=1000 mean=500.5 p50=500 p90=900 "
                         "p95=950 p99=990 p99.9=999 clamped_low=0 clamped_high=0");
    CHECK_THROWS(std::invalid_argument, h.quantile(-0.001));
    CHECK_THROWS(std::invalid_argument, h.quantile(1.01));
    CHECK_THROWS(std::invalid_argument, h.quantile(std::numeric_limits<double>::quiet_NaN()));
}

static void check_range() {
    CHECK_THROWS(std::invalid_argument, HdrHistogram(11, 10));
    CHECK_THROWS(std::invalid_argument, HdrHistogram(1, 100, 0));
    CHECK_THROWS(std::invalid_argument, HdrHistogram(1, 100, 4));
    constexpr auto needed = HdrHistogram::required_buckets(10, 20, 3);
    static_assert(needed == 11);
    std::array<Value, needed + 1> storage;
    storage.fill(42);
    CHECK_THROWS(std::invalid_argument, HdrHistogram(std::span{storage}.first(10), 10, 20, 3));
    HdrHistogram h(storage, 10, 20, 3);
    CHECK(h.record(0) && h.record(14) && h.record(largest));
    CHECK(h.min() == 10 && h.max() == 20 && h.quantile(0.5) == 14);
    CHECK(h.mean() == 44.0 / 3 && h.count() == 3);
    CHECK(h.clamped_low() == 1 && h.clamped_high() == 1);
    CHECK(storage[0] == 1 && storage[4] == 1 && storage[10] == 1);
    CHECK(storage[1] == 0 && storage.back() == 42);

    HdrHistogram single(60'000'000'000ULL, 60'000'000'000ULL);
    CHECK(single.record(10) && single.record(largest));
    CHECK(single.mean() == 60'000'000'000.0 && single.quantile(0.9) == single.max());

    // A range starting and ending inside coarse buckets keeps the correct
    // global bin indices and never reports values outside the observed range.
    HdrHistogram partial(59'000'000'001ULL, 60'000'000'000ULL, 3);
    CHECK(partial.record(1) && partial.record(59'000'000'002ULL));
    CHECK(partial.record(59'999'999'999ULL) && partial.record(largest));
    CHECK(partial.quantile(0.50) >= partial.min() && partial.quantile(0.50) < 59'030'000'000ULL);
    CHECK(partial.quantile(0.75) <= partial.max() && partial.quantile(0.75) > 59'970'000'000ULL);

    HdrHistogram all(0, largest);
    CHECK(all.record(0) && all.record(0) && all.record(largest) && all.record(largest));
    CHECK(all.quantile(0.5) == 0 && all.quantile(0.75) == largest - ((Value{1} << 52) - 1));
    CHECK(all.mean() == static_cast<double>(largest) / 2);
    CHECK(all.min() == 0 && all.max() == largest);
}

static void check_merge() {
    HdrHistogram a, b, c, left, right, bc, reference;
    std::array<HdrHistogram*, 3> parts{&a, &b, &c};
    for (Value i = 0; i < 10001; ++i) {
        const auto sample = i * i * i;
        CHECK(parts[i % 3]->record(sample));
        CHECK(reference.record(sample));
    }
    CHECK(left.merge(a) && left.merge(b) && left.merge(c));
    CHECK(bc.merge(b) && bc.merge(c) && right.merge(a) && right.merge(bc));
    CHECK(left.summary() == right.summary() && left.summary() == reference.summary());
    for (int i = 0; i <= 1000; ++i) {
        const double q = i / 1000.0;
        CHECK(left.quantile(q) == right.quantile(q));
        CHECK(left.quantile(q) == reference.quantile(q));
    }
    CHECK(!left.merge(HdrHistogram(1, 60'000'000'000ULL, 2)));
    CHECK(!left.merge(HdrHistogram(2, 60'000'000'000ULL, 3)));
    CHECK(!left.merge(HdrHistogram(1, 60'000'000'001ULL, 3)));
    CHECK(left.summary() == reference.summary());
}

static void check_overflow() {
    // Double one bin repeatedly to exercise the full count range in 64 steps.
    HdrHistogram full(largest, largest), power(largest, largest);
    CHECK(power.record(largest));
    for (unsigned bit = 0; bit < 64; ++bit) {
        CHECK(full.merge(power));
        if (bit != 63) {
            CHECK(power.merge(power));
        }
    }
    CHECK(full.count() == largest && full.mean() == static_cast<double>(largest));
    const auto before = full.summary();
    CHECK(!full.record(0) && !full.merge(power));
    CHECK(before == full.summary());

    // Half of 2^54+1 rounds down in double. Nearest rank must select the 2.
    HdrHistogram halves(1, 2);
    CHECK(halves.record(1) && halves.record(2));
    for (int i = 0; i < 53; ++i) {
        CHECK(halves.merge(halves));
    }
    CHECK(halves.record(2) && halves.quantile(0.5) == 2);
}

int main() {
    check_distribution(1, 64);
    check_distribution(2, 512);
    check_distribution(3, 1024);
    check_summary();
    check_range();
    check_merge();
    check_overflow();
}
