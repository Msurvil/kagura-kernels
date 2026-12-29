#include "check.hpp"
#include "conf_depth/controller.hpp"

#include <array>
#include <bit>
#include <cstdint>

namespace reference {

using Trace = std::array<double, conf_depth::depth_limit>;

// Sum disjoint outcomes, including the correction at the first rejection
// and the extra verifier token when all proposals pass.
long double committed(const Trace& trace, int depth) {
    long double total = 0.0L;
    long double prefix = 1.0L;
    for (int i = 0; i < depth; ++i) {
        const long double p = trace[static_cast<std::size_t>(i)];
        total += prefix * (1.0L - p) * (i + 1);
        prefix *= p;
    }
    return total + prefix * (depth + 1);
}

double utility(const Trace& trace, int depth, const conf_depth::Config& config) {
    const long double cost = config.verify_ms[static_cast<std::size_t>(depth - 1)] +
                             depth * static_cast<long double>(config.draft_ms);
    return static_cast<double>(reference::committed(trace, depth) / cost);
}

std::uint64_t bits(double value) {
    return std::bit_cast<std::uint64_t>(value);
}

}  // namespace reference

int main() {
    for (int run = 0; run < 512; ++run) {
        conf_depth::Config config;
        config.k_min = run % 8 + 1;
        config.tau_stop = (run % 5) / 32.0;
        config.draft_ms = (1 + run % 4) / 32.0;
        reference::Trace trace{};
        for (int i = 0; i < 8; ++i) {
            trace[static_cast<std::size_t>(i)] = (1 + (run * 13 + i * i + i * run) % 16) / 16.0;
            config.verify_ms[static_cast<std::size_t>(i)] = 1.0 + (i * i) / 128.0;
        }

        conf_depth::Controller a(config);
        conf_depth::Controller b(config);
        double survival = 1.0;
        for (int t = 1; t <= 8; ++t) {
            const double p = trace[static_cast<std::size_t>(t - 1)];
            const auto next = t < 8 ? std::optional<double>{trace[static_cast<std::size_t>(t)]}
                                    : std::nullopt;
            const auto x = a.step(std::array{p}, next);
            const auto y = b.step(std::array{static_cast<float>(p)}, next);
            CHECK(x && y);
            CHECK(x->reason == y->reason && x->depth == y->depth);
            CHECK(reference::bits(x->utility) == reference::bits(y->utility));
            CHECK(reference::bits(x->survival) == reference::bits(y->survival));

            survival *= p;
            const double utility = reference::utility(trace, t, config);
            CHECK(test::close(x->survival, survival));
            CHECK(test::close(x->expected_committed,
                              static_cast<double>(reference::committed(trace, t))));
            CHECK(test::close(x->utility, utility));
            if (t == 8) {
                CHECK(x->stop() && !x->next_utility);
                break;
            }
            const double forecast = reference::utility(trace, t + 1, config);
            CHECK(x->next_utility && test::close(*x->next_utility, forecast));
            const bool stop = t >= config.k_min && (survival < config.tau_stop || forecast < utility);
            CHECK(x->stop() == stop);
            if (stop) {
                break;
            }
        }
    }

    // For a constant conditional probability and affine costs the first
    // marginal drop also gives the global maximum. Ties choose the later K.
    conf_depth::Config config;
    config.tau_stop = 0;
    for (int n = 1; n <= 100; ++n) {
        reference::Trace trace{};
        trace.fill(n / 100.0);
        int optimum = 1;
        for (int t = 2; t <= 8; ++t) {
            if (reference::utility(trace, t, config) >= reference::utility(trace, optimum, config)) {
                optimum = t;
            }
        }
        conf_depth::Controller controller(config);
        for (int t = 1; t <= optimum; ++t) {
            const auto d = controller.step(std::array{trace.front()});
            CHECK(d && d->stop() == (t == optimum));
        }
    }
}
