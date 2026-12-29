#pragma once

#include "leak_guard/sampler.hpp"

#include <array>
#include <functional>
#include <type_traits>

namespace leak_guard {

struct GuardConfig {
    std::uint32_t warmup_iterations{3};
    std::uint32_t measured_iterations{20};
    bool require_vram{};
    bool require_close_wait{};

    double max_rss_slope{};
    std::uint64_t max_rss_delta{};
    double max_virtual_slope{};
    std::uint64_t max_virtual_delta{};
    double max_fd_slope{};
    std::uint64_t max_fd_delta{};
    double max_vram_slope{};
    std::uint64_t max_vram_leak_bytes{};
    double max_close_wait_slope{};
    std::uint64_t max_close_wait_delta{};
};

enum class Status {
    passed,
    leaked,
    invalid_config,
    lifecycle_failed,
    sampling_failed,
    missing_metric,
    inconsistent_metrics
};

enum class Metric : std::size_t { rss, virtual_memory, fd, vram, close_wait, count };
inline constexpr auto metric_count = static_cast<std::size_t>(Metric::count);

struct MetricResult {
    double max_slope{};
    std::uint64_t max_delta{};
    bool available{};
    std::uint64_t start{};
    std::uint64_t end{};
    double slope{};

    // Keep the sign separate to preserve the entire unsigned counter range.
    bool decreased() const noexcept { return end < start; }
    std::uint64_t delta_magnitude() const noexcept {
        return decreased() ? start - end : end - start;
    }
    bool slope_exceeded() const noexcept { return available && slope > max_slope; }
    bool delta_exceeded() const noexcept {
        return available && !decreased() && delta_magnitude() > max_delta;
    }
};

struct Report {
    Status status{Status::invalid_config};
    GuardConfig config{};
    std::uint32_t completed_warmups{};
    std::uint32_t completed_iterations{};
    std::uint64_t samples{};
    std::array<MetricResult, metric_count> metrics{};

    const MetricResult& metric(Metric id) const {
        return metrics.at(static_cast<std::size_t>(id));
    }
    int exit_code() const noexcept {
        return status == Status::passed ? 0 : status == Status::leaked ? 1 : 2;
    }
};

class LeakRegressionGuard {
public:
    explicit LeakRegressionGuard(GuardConfig config = {}) noexcept : config_(config) {}

    // Run synchronously. A void lifecycle succeeds on return. A bool lifecycle
    // may return false to abort. Both may throw to signal failure.
    template<class Lifecycle>
    Report run(Sampler& sampler, Lifecycle&& lifecycle) const noexcept {
        using Result = std::invoke_result_t<Lifecycle&>;
        static_assert(std::is_void_v<Result> || std::is_same_v<Result, bool>,
                      "A lifecycle must return void or bool");
        auto cycle = [&]() -> bool {
            if constexpr (std::is_void_v<Result>) {
                std::invoke(lifecycle);
                return true;
            } else {
                return std::invoke(lifecycle);
            }
        };
        return run_impl(sampler, &cycle, [](void* context) {
            return (*static_cast<decltype(cycle)*>(context))();
        });
    }

private:
    Report run_impl(Sampler&, void*, bool (*)(void*)) const noexcept;
    GuardConfig config_;
};

} // namespace leak_guard
