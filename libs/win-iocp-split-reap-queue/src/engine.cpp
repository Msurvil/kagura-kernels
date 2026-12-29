#include "worker.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace split_reap {
namespace {

void validate_depths(QueueDepths depths) {
    constexpr auto limit = SplitReapIoEngine::max_depth;
    if (!depths.foreground || !depths.background ||
        depths.foreground > limit || depths.background > limit) {
        throw std::invalid_argument("Invalid I/O queue depth");
    }
}

detail::Timeout bounded(detail::Timeout timeout) {
    // Reserve the all-ones millisecond value for infinite waits during shutdown.
    return std::clamp(timeout, detail::Timeout{0}, detail::Timeout{0xfffffffeLL});
}

} // namespace

SplitReapIoEngine::SplitReapIoEngine(const std::filesystem::path& file, QueueDepths depths) {
    validate_depths(depths);
    auto lanes = detail::open_file(file, depths);
    foreground_ = std::move(lanes.foreground);
    background_ = std::move(lanes.background);
}

SplitReapIoEngine::SplitReapIoEngine(SimulatedDevice device, QueueDepths depths) {
    validate_depths(depths);
    using SimLane = detail::WorkerLane<detail::SimulatedReader>;
    const detail::SimulatedReader reader{device};
    foreground_ = std::make_unique<SimLane>(Lane::Foreground, depths.foreground, reader);
    background_ = std::make_unique<SimLane>(Lane::Background, depths.background, reader);
}

SplitReapIoEngine::~SplitReapIoEngine() = default;

Submission SplitReapIoEngine::submit(Lane lane, std::uint64_t offset, std::span<std::byte> destination) {
    constexpr auto max_end = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (destination.empty() || destination.size() > max_read_size ||
        offset > max_end - destination.size()) {
        return {};
    }
    switch (lane) {
    case Lane::Foreground:
        return foreground_->submit(offset, destination);
    case Lane::Background:
        return background_->submit(offset, destination);
    }
    return {};
}

std::optional<IoCompletion> SplitReapIoEngine::reap_foreground(detail::Timeout timeout) {
    return foreground_->reap(bounded(timeout));
}

std::optional<IoCompletion> SplitReapIoEngine::reap_background(detail::Timeout timeout) {
    return background_->reap(bounded(timeout));
}

} // namespace split_reap
