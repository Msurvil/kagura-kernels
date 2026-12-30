#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace trs {

enum class Kernel { Auto, Scalar };

bool avx2_available() noexcept;
double global_norm(std::span<const float> gradient, Kernel kernel = Kernel::Auto) noexcept;

struct ClipConfig {
    double max_norm = 1.0;
    double epsilon = 1e-6;
    double ema_decay = 0.95;
    double spike_factor = 4.0;
    std::uint32_t window = 100;
    bool skip_spikes = false;
    bool operator==(const ClipConfig&) const = default;
};

struct GradStats {
    ClipConfig config{};
    double ema_norm = 0;
    std::uint64_t accepted = 0;
    std::uint64_t clipped = 0;
    std::uint64_t spikes = 0;
    std::uint64_t skipped = 0;
    std::array<std::uint64_t, 4> history{}; // Bit i records a clip at ring index i.
    bool operator==(const GradStats&) const = default;
};

struct ClipResult {
    double norm;
    double coefficient;
    bool spike;
    bool skip;
};

bool valid(const ClipConfig& config) noexcept;
bool valid(const GradStats& state) noexcept;

class GradClipTracker {
public:
    explicit GradClipTracker(ClipConfig config = {});
    static GradClipTracker restore(const GradStats& state);
    ClipResult observe(double norm) noexcept;
    ClipResult clip(std::span<float> gradient, Kernel kernel = Kernel::Auto) noexcept;
    double clip_rate() const noexcept;
    const GradStats& state() const noexcept { return state_; }

private:
    GradStats state_;
};

} // namespace trs
