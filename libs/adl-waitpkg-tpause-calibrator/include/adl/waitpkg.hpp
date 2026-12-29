#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace adl::waitpkg {

struct cpu_features {
    bool tsc{};
    bool invariant_tsc{};
    bool waitpkg{};
};

[[nodiscard]] cpu_features probe() noexcept;

// The first two values are the architectural TPAUSE control bits.
enum class strategy : std::uint8_t { c0_2 = 0, c0_1 = 1, pause, spin, yield };
enum class time_source { automatic, steady };

inline constexpr std::chrono::nanoseconds min_target{500};
inline constexpr std::chrono::nanoseconds max_target{50'000};

class wait_plan {
public:
    // Reusable on threads with the same CPU features and TSC rate.
    void wait() const noexcept;

    [[nodiscard]] constexpr strategy method() const noexcept { return method_; }
    [[nodiscard]] constexpr std::chrono::nanoseconds target() const noexcept { return target_; }
    // Zero selects the steady-clock fallback.
    [[nodiscard]] constexpr std::uint64_t ticks() const noexcept { return ticks_; }

private:
    friend class calibrator;
    constexpr wait_plan(strategy method, std::chrono::nanoseconds target, std::uint64_t ticks)
        : method_(method), target_(target), ticks_(ticks) {}

    strategy method_;
    std::chrono::nanoseconds target_;
    std::uint64_t ticks_;
};

class calibrator {
public:
    // Samples the local TSC against steady_clock. Construct outside the hot path.
    explicit calibrator(time_source source = time_source::automatic);

    [[nodiscard]] cpu_features features() const noexcept { return features_; }
    // Zero means no reliable TSC measurement was available.
    [[nodiscard]] double ticks_per_ns() const noexcept { return rate_; }
    [[nodiscard]] std::optional<double> to_nanoseconds(std::uint64_t ticks) const noexcept;

    // Rejects out-of-range durations and unknown strategies. Both TPAUSE
    // strategies resolve to PAUSE when WAITPKG or usable timing is missing.
    [[nodiscard]] std::optional<wait_plan> prepare(
        std::chrono::nanoseconds target, strategy requested = strategy::c0_2) const noexcept;

    // Measures and compensates for median call and wake latency at this target.
    // A tuned call can finish early. Use prepare() for the full TSC interval.
    [[nodiscard]] std::optional<wait_plan> tune(
        std::chrono::nanoseconds target, strategy requested = strategy::c0_2) const noexcept;

private:
    cpu_features features_;
    double rate_;
};

} // namespace adl::waitpkg
