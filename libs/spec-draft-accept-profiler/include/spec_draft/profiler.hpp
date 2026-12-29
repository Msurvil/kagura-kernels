#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace spec_draft {

inline constexpr std::size_t max_depth = 128;
inline constexpr std::size_t max_phases = 32;
inline constexpr std::size_t max_tag_bytes = 31;
inline constexpr std::size_t max_window = 1024;

struct Config {
    std::uint64_t baseline_us{}; // Autoregressive latency for one token.
    std::size_t window_rounds = 64;
    double drift_threshold = 0.15;

    [[nodiscard]] bool valid() const noexcept;
};

struct Round {
    std::size_t draft_len{};
    std::size_t accepted_len{};
    std::uint64_t t_draft_us{};
    std::uint64_t t_verify_us{};
    std::uint64_t t_io_us = 0;
    std::uint64_t t_rollback_us = 0;
    std::string_view phase_tag{};

    [[nodiscard]] constexpr std::size_t committed() const noexcept { return accepted_len + 1; }
};

enum class Status { ok, invalid_depth, invalid_acceptance, invalid_tag, phase_limit, overflow };

struct Timings {
    std::uint64_t draft_us{}, verify_us{}, io_us{}, rollback_us{};

    [[nodiscard]] constexpr std::uint64_t total_us() const noexcept {
        return draft_us + verify_us + io_us + rollback_us;
    }
    [[nodiscard]] double share(std::uint64_t component_us) const noexcept;
    bool operator==(const Timings&) const = default;
};

struct Totals {
    std::uint64_t rounds{}, drafted{}, accepted{}, rejections{};
    Timings time{};

    [[nodiscard]] constexpr std::uint64_t committed() const noexcept { return accepted + rounds; }
    [[nodiscard]] double mean_committed() const noexcept;
    [[nodiscard]] double accepted_fraction() const noexcept;
    [[nodiscard]] double alpha() const noexcept;
    [[nodiscard]] double tokens_per_second() const noexcept;
    [[nodiscard]] double speedup(std::uint64_t baseline_us) const noexcept;
    bool operator==(const Totals&) const = default;
};

struct Phase {
    [[nodiscard]] std::string_view tag() const noexcept { return {name.data(), size}; }
    Totals totals{};

private:
    friend class RoundProfiler;
    std::array<char, max_tag_bytes> name{};
    std::size_t size{};
};

// Counts retain the exact denominators, including for mixed draft depths.
struct Position {
    std::uint64_t offered{};  // K >= i
    std::uint64_t reached{};  // K >= i and A >= i - 1
    std::uint64_t accepted{}; // A >= i
    double geometric_survival{};

    [[nodiscard]] double alpha() const noexcept;
    [[nodiscard]] double survival() const noexcept;
};

struct Analysis {
    std::array<Position, max_depth + 1> positions{}; // One-based.
    double fitted_alpha{};
    double geometric_mean_committed{};
};

enum class Direction { steady, rise, fall };

struct Drift {
    bool ready{};
    double previous_alpha{}, recent_alpha{}, delta{};
    Direction direction{};
    std::uint64_t rises{}, falls{}, last_change_round{};
    bool operator==(const Drift&) const = default;
};

class RoundProfiler {
public:
    explicit RoundProfiler(Config config);
    [[nodiscard]] Status ingest(const Round& round) noexcept;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const Totals& totals() const noexcept { return totals_; }
    [[nodiscard]] double speedup() const noexcept { return totals_.speedup(config_.baseline_us); }
    [[nodiscard]] const Drift& drift() const noexcept { return drift_; }
    [[nodiscard]] std::span<const Phase> phases() const noexcept {
        return {phases_.data(), phase_count_};
    }
    // Both spans include the zero bucket and extend through the largest observed K.
    [[nodiscard]] std::span<const Totals> by_depth() const noexcept {
        return {depth_.data(), largest_k_ + 1};
    }
    [[nodiscard]] std::span<const Totals> by_accepted() const noexcept {
        return {length_.data(), largest_k_ + 1};
    }
    [[nodiscard]] Analysis analyze() const noexcept;

private:
    friend struct Checkpoint;
    struct Sample {
        std::uint16_t k{}, a{};
    };
    struct Window {
        std::uint64_t accepted{}, trials{};
        void replace(Sample outgoing, Sample incoming) noexcept;
    };

    static bool valid_tag(std::string_view tag) noexcept;
    Phase& add_phase(std::string_view tag) noexcept;
    void slide(Sample sample, std::uint64_t round_number) noexcept;

    Config config_;
    Totals totals_{};
    std::array<Totals, max_depth + 1> depth_{}, length_{};
    std::size_t largest_k_{};
    std::array<Phase, max_phases> phases_{};
    std::size_t phase_count_{};
    std::array<Sample, 2 * max_window> ring_{};
    Window previous_{}, recent_{};
    Drift drift_{};
};

} // namespace spec_draft
