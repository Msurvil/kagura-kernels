#pragma once

#include "trs/grad_clip.hpp"
#include "trs/schedule.hpp"

#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>

namespace trs {

struct TrainingState {
    std::uint64_t step = 0;
    std::uint64_t epoch = 0;
    std::uint64_t tokens_seen = 0;
    std::uint64_t rng_state = 0;
    LrState lr_state{};
    double ema_loss = 0;
    GradStats grad_stats{};
    double best_val_loss = std::numeric_limits<double>::infinity();
    bool operator==(const TrainingState&) const = default;
};

struct RestoredCheckpoint {
    TrainingState state;
    bool from_previous;
};

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept;

class CheckpointManager {
public:
    // One writer per path. The parent directory must already exist.
    explicit CheckpointManager(std::filesystem::path path);
    void save(const TrainingState& state) const;
    // Empty on first run. Throws if files exist but neither is valid.
    std::optional<RestoredCheckpoint> load() const;

private:
    std::filesystem::path path_, previous_, temporary_, previous_temporary_, directory_;
};

} // namespace trs
