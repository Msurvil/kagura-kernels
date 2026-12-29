#include "draft_promo/sim_backend.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace draft_promo {

SimBackend::SimBackend(std::size_t capacity_per_stream) {
    if (capacity_per_stream == 0) {
        throw std::invalid_argument("stream capacity must be positive");
    }
    transfer_.queue.resize(capacity_per_stream);
    compute_.queue.resize(capacity_per_stream);
}

const SimBackend::Event* SimBackend::Lane::next() const noexcept {
    return done == issued ? nullptr : &queue[done % queue.size()];
}

Fence SimBackend::try_submit(Stream stream, Job job) noexcept {
    auto& lane = stream == Stream::Transfer ? transfer_ : compute_;
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    const auto start = std::max(now_, lane.available);
    if (!job.work.callback || lane.issued == limit ||
        lane.issued - lane.done == lane.queue.size() || job.work.ticks > limit - start) {
        return {};
    }
    lane.available = start + job.work.ticks;
    lane.queue[lane.issued % lane.queue.size()] = {job, lane.available};
    return {stream, ++lane.issued};
}

std::uint64_t SimBackend::completed(Stream stream) const noexcept {
    return stream == Stream::Transfer ? transfer_.done : compute_.done;
}

bool SimBackend::advance_to(std::uint64_t tick) noexcept {
    if (tick < now_) {
        return false;
    }
    for (;;) {
        const auto* transfer = transfer_.next();
        const auto* compute = compute_.next();
        const bool copy_first = transfer && (!compute || transfer->due <= compute->due);
        const auto* event = copy_first ? transfer : compute;
        if (!event || event->due > tick) {
            break;
        }
        now_ = event->due;
        event->job.execute();
        ++(copy_first ? transfer_ : compute_).done;
    }
    now_ = tick;
    return true;
}

bool SimBackend::wait(Fence fence) noexcept {
    const auto& lane = fence.stream == Stream::Transfer ? transfer_ : compute_;
    if (!fence || fence.sequence > lane.issued) {
        return false;
    }
    if (fence.sequence > lane.done) {
        advance_to(lane.queue[(fence.sequence - 1) % lane.queue.size()].due);
    }
    return true;
}

} // namespace draft_promo
