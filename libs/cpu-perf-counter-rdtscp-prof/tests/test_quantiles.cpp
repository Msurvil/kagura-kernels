#include "check.hpp"
#include "rdtscp_prof/histogram.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace {
using Samples = std::vector<std::uint64_t>;

void compare_sorted(Samples& values) {
    rdtscp_prof::HdrHistogram hist;
    for (auto value : values) {
        CHECK(hist.record(value));
    }
    std::sort(values.begin(), values.end());
    CHECK(hist.count() == values.size());
    CHECK(hist.max() == values.back());
    double worst = 0;
    for (unsigned p = 1; p <= 100; ++p) {
        const auto exact = values[(values.size() * p + 99) / 100 - 1];
        const auto estimate = hist.percentile(p);
        if (exact == 0) {
            CHECK(estimate == 0);
        } else {
            const double error = std::abs(static_cast<double>(estimate) /
                                          static_cast<double>(exact) - 1.0);
            worst = std::max(worst, error);
        }
    }
    std::printf("%zu samples, maximum relative error %.8f\n", values.size(), worst);
    CHECK(worst < 0.01);
}
} // namespace

int main() {
    constexpr std::uint64_t ten_seconds_ns = 10'000'000'000ULL;
    std::mt19937_64 rng(0x24c0ffee);
    Samples values;
    for (int i = 0; i < 100003; ++i) {
        values.push_back(rng() % (ten_seconds_ns + 1));
    }
    ::compare_sorted(values);

    values.clear();
    for (int i = 0; i < 100000; ++i) {
        const auto power = rng() % 34;
        const auto base = std::uint64_t{1} << power;
        values.push_back(std::min(ten_seconds_ns, base + rng() % base));
    }
    ::compare_sorted(values);

    values.assign(50, 0);
    values.insert(values.end(), 45, 129);
    values.insert(values.end(), 4, 2'571'123);
    values.push_back(ten_seconds_ns);
    ::compare_sorted(values);
}
