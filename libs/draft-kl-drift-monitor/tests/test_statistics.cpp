#include "draft_kl/monitor.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <span>

namespace test {

void verify_summary(draft_kl::Summary actual, std::span<const draft_kl::Metrics> samples) {
    const double n = static_cast<double>(samples.size());
    double kl = 0.0, jsd = 0.0, matches = 0.0;
    for (const auto& sample : samples) {
        kl += sample.kl;
        jsd += sample.jsd;
        matches += sample.top1_match ? 1.0 : 0.0;
    }
    kl /= n;
    jsd /= n;
    double kl_squares = 0.0, jsd_squares = 0.0;
    for (const auto& sample : samples) {
        kl_squares += (sample.kl - kl) * (sample.kl - kl);
        jsd_squares += (sample.jsd - jsd) * (sample.jsd - jsd);
    }
    const double df = n > 1.0 ? n - 1.0 : 1.0;
    CHECK(actual.count == samples.size());
    CHECK(test::close(actual.mean_kl, kl));
    CHECK(test::close(actual.mean_jsd, jsd));
    CHECK(test::close(actual.stddev_kl, std::sqrt(kl_squares / df)));
    CHECK(test::close(actual.stddev_jsd, std::sqrt(jsd_squares / df)));
    CHECK(test::close(actual.top1_rate, matches / n));
}

void verify_window(std::size_t width) {
    draft_kl::DriftMonitor monitor({width, 0.25, 0.5});
    std::array<draft_kl::Metrics, 4097> series{};
    CHECK(monitor.window().count == 0 && monitor.lifetime().stddev_kl == 0.0);
    double kl = 0.0, jsd = 0.0, cusum = 0.0;
    for (std::size_t i = 0; i < series.size(); ++i) {
        const draft_kl::Metrics point{static_cast<double>((i * 7) % 17) / 16.0,
                                     static_cast<double>((i * 3) % 9) / 16.0, i % 5 != 0};
        series[i] = point;
        monitor.update(point);
        kl = i == 0 ? point.kl : 0.75 * kl + 0.25 * point.kl;
        jsd = i == 0 ? point.jsd : 0.75 * jsd + 0.25 * point.jsd;
        cusum = (std::max)(0.0, cusum + point.kl - 0.5);
        CHECK(test::close(monitor.ewma_kl(), kl));
        CHECK(test::close(monitor.ewma_jsd(), jsd));
        CHECK(test::close(monitor.cusum(), cusum));
        const auto prefix = std::span(series).first(i + 1);
        test::verify_summary(monitor.window(), prefix.last((std::min)(width, prefix.size())));
        if (i % 101 == 0 || i + 1 == series.size()) {
            test::verify_summary(monitor.lifetime(), prefix);
        }
    }
    monitor.update({});
    monitor.update({std::numeric_limits<double>::infinity(), 0.4, false});
    CHECK(monitor.invalid_count() == 1 && monitor.infinite_kl_count() == 1);
    CHECK(monitor.lifetime().count == series.size());
    CHECK(test::close(monitor.cusum(), cusum));
    test::verify_summary(monitor.window(), std::span(series).last(width));
    monitor.reset_detection();
    CHECK(monitor.lifetime().count == series.size() && monitor.invalid_count() == 1);
    CHECK(monitor.rolling_kl() == 0 && monitor.ewma_kl() == 0 && monitor.cusum() == 0);
    monitor.update({0.25, 0.02, true});
    CHECK(monitor.ewma_kl() == 0.25 && monitor.window().count == 1);
    monitor.reset();
    CHECK(monitor.lifetime().count == 0 && monitor.window().count == 0);
    CHECK(monitor.invalid_count() == 0 && monitor.infinite_kl_count() == 0);
}

}  // namespace test

int main() {
    test::verify_window(1);
    test::verify_window(2);
    test::verify_window(7);
    test::verify_window(draft_kl::DriftMonitor::max_window_size);

    draft_kl::DriftMonitor monitor({32, 1.0, 0.5});
    monitor.update({740.0, 0.69, false});
    monitor.update({1e-20, 1e-21, true});
    CHECK(monitor.ewma_kl() == 1e-20 && monitor.ewma_jsd() == 1e-21);

    monitor.reset();
    monitor.update({740.0, 0.69, false});
    for (int i = 0; i < 32; ++i) {
        monitor.update({0.1, 0.01, true});
    }
    CHECK(test::close(monitor.window().stddev_kl, 0.0));
    CHECK(test::close(monitor.window().stddev_jsd, 0.0));

    // Do not simply clamp a real but much smaller residual variance to zero.
    monitor.reset();
    monitor.update({740.0, 0.69, false});
    for (int i = 0; i < 32; ++i) {
        monitor.update({0.1 + (i % 2) * 1e-8, 0.01, true});
    }
    CHECK(test::close(monitor.window().stddev_kl, 5e-9 * std::sqrt(32.0 / 31.0), 1e-16));
}
