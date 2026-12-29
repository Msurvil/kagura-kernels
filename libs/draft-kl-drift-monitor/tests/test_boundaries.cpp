#include "draft_kl/guard.hpp"
#include "test_support.hpp"

#include <array>
#include <bit>

namespace test {

constexpr double nan_value = std::bit_cast<double>(std::uint64_t{0x7ff8000000000001ULL});
constexpr double infinity = std::numeric_limits<double>::infinity();

void check_inputs() {
    using draft_kl::InputError;
    constexpr std::array<double, 0> empty{};
    constexpr std::array one{1.0};
    constexpr std::array two{0.5, 0.5};
    CHECK(draft_kl::measure_dense(empty, empty).error == InputError::Size);
    CHECK(draft_kl::measure_dense(one, two).error == InputError::Size);
    CHECK(draft_kl::measure_dense(one, one).valid());
    CHECK(draft_kl::measure_dense(one, std::array{0.0}).error == InputError::Mass);
    const auto within = draft_kl::measure_dense(two, std::array{0.5000002, 0.5000002});
    CHECK(within.valid() && within.kl == 0.0);
    CHECK(draft_kl::measure_dense(two, std::array{0.5, 0.500002}).error == InputError::Mass);
    CHECK(draft_kl::measure_dense(two, std::array{0.5, 0.499998}).error == InputError::Mass);

    std::array<draft_kl::TokenProbability, 65> tokens{};
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = {static_cast<std::uint32_t>(i), i == 0 ? 1.0 : 0.0};
    }
    const auto valid = std::span(tokens).first(16);
    CHECK(draft_kl::measure_top_k(valid, tokens).error == InputError::Size);
    CHECK(draft_kl::measure_top_k(valid.first(15), valid).error == InputError::Size);
    CHECK(draft_kl::measure_top_k({}, valid).error == InputError::Size);
    for (double x : {test::nan_value, test::infinity, -test::infinity, -0.001, 1.001}) {
        const std::array bad{0.5, x};
        CHECK(draft_kl::measure_dense(bad, two).error == InputError::Probability);
        CHECK(draft_kl::measure_dense(two, bad).error == InputError::Probability);
        tokens[15].probability = x;
        CHECK(draft_kl::measure_top_k(valid, valid).error == InputError::Probability);
        CHECK(!draft_kl::Metrics{0.1, x, true}.valid());
    }
    tokens[15] = {1, 0.0};
    CHECK(draft_kl::measure_top_k(valid, valid).error == InputError::DuplicateToken);
    CHECK(!draft_kl::Metrics{-1.0, 0.0, false}.valid());
    CHECK(!draft_kl::Metrics{test::nan_value, 0.0, true}.valid());
    CHECK(!draft_kl::Metrics{}.valid());
}

void check_config() {
    for (const auto& config : {
             draft_kl::MonitorConfig{0},
             draft_kl::MonitorConfig{draft_kl::DriftMonitor::max_window_size + 1},
             draft_kl::MonitorConfig{2, 0.0}, draft_kl::MonitorConfig{2, 1.01},
             draft_kl::MonitorConfig{2, test::nan_value}, draft_kl::MonitorConfig{2, 1.0, -0.1},
             draft_kl::MonitorConfig{2, 1.0, test::infinity}}) {
        CHECK(test::rejects([&] { (void)draft_kl::DriftMonitor(config); }));
    }
    for (const auto& config : {
             draft_kl::GuardConfig{.catastrophic_kl = 0.0},
             draft_kl::GuardConfig{.catastrophic_kl = test::infinity},
             draft_kl::GuardConfig{.rolling_kl_limit = 0.2},
             draft_kl::GuardConfig{.rolling_kl_limit = test::nan_value},
             draft_kl::GuardConfig{.cusum_limit = 0.0},
             draft_kl::GuardConfig{.cusum_limit = test::infinity},
             draft_kl::GuardConfig{.recovery_kl = -0.1},
             draft_kl::GuardConfig{.recovery_kl = 0.21},
             draft_kl::GuardConfig{.probe_interval = 0},
             draft_kl::GuardConfig{.recovery_probes = 0}}) {
        CHECK(test::rejects([&] { (void)draft_kl::DriftGuard(config); }));
    }
}

}  // namespace test

int main() {
    test::check_inputs();
    test::check_config();
}
