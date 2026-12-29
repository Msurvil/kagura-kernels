#pragma once

#include "l2prefetch/stream.hpp"

#include <array>
#include <string>

namespace l2prefetch {

struct Trial {
    Setting setting;
    bool measure;
};

// One instance per worker. A plan stays valid until complete() on that stride.
class StridePrefetchTuner {
public:
    static constexpr std::size_t window_size = 5;
    static constexpr std::size_t warmup_calls = candidates.size() * window_size;
    static constexpr std::size_t probe_period = 128;

    // Time a stream automatically. Empty inputs leave tuning state unchanged.
    std::uint64_t run(std::span<const std::byte> data, std::size_t stride);

    // For external timing, call complete() once for each plan used. Supply a
    // positive finite cost in ns/byte only when the plan requests measurement.
    Trial plan(std::size_t stride) const;
    void complete(std::size_t stride, double ns_per_byte = 0);
    bool ready(std::size_t stride) const;
    Setting best(std::size_t stride) const;

    std::string save_profile() const;
    bool load_profile(std::string_view text) noexcept;

private:
    using Window = std::array<double, window_size>;
    struct State {
        std::array<Window, candidates.size()> samples{};
        std::size_t cursor = 0;
        std::size_t winner = 0;
        std::size_t skip = 0;
        bool ready = false;
        bool filled = false;

        std::size_t candidate() const noexcept;
        void advance(double cost);
    };
    std::array<State, block_strides.size()> states_{};
};

} // namespace l2prefetch
