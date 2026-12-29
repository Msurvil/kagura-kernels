#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace entropy_probe {

using Count = std::uint64_t;
enum class Phase { all, prefill, decode };

// A single writer owns the probe. Readers may share it while updates are paused.
class Probe {
public:
    Probe(std::size_t layers, std::size_t experts, bool split_phases = false);

    [[nodiscard]] std::size_t layers() const noexcept { return layers_; }
    [[nodiscard]] std::size_t experts() const noexcept { return experts_; }
    [[nodiscard]] bool split_phases() const noexcept { return split_; }

    // Split probes require a concrete phase on every write. Rejected updates
    // (bad index, phase, width or overflow) leave all counters unchanged.
    [[nodiscard]] bool record(std::size_t layer, std::size_t expert,
                              Phase phase = Phase::all, Count weight = 1) noexcept;
    [[nodiscard]] bool add_histogram(std::size_t layer, std::span<const Count> counts,
                                     Phase phase = Phase::all) noexcept;
    void clear() noexcept;

    [[nodiscard]] std::span<const Count> counts(std::size_t layer,
                                                Phase phase = Phase::all) const;
    [[nodiscard]] Count total(std::size_t layer, Phase phase = Phase::all) const;

private:
    [[nodiscard]] bool accepts(std::size_t layer, Phase phase) const noexcept;
    [[nodiscard]] const Count* row(std::size_t layer, Phase phase) const;

    std::size_t layers_;
    std::size_t experts_;
    bool split_;
    // Each row starts with its total. Split layers store all, prefill, decode.
    std::size_t stride_;
    std::vector<Count> data_;
};

} // namespace entropy_probe
