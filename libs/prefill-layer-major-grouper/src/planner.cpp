#include "prefill/planner.hpp"
#include "validate.hpp"

#include <algorithm>
#include <array>

namespace prefill {

std::size_t Plan::wave_count() const noexcept {
    std::uint32_t waves = 0;
    for (const auto& w : workers) {
        waves = std::max(waves, w.tile_count);
    }
    return waves;
}

double Plan::imbalance() const noexcept {
    std::uint32_t peak = 0;
    std::uint64_t total = 0;
    for (const auto& w : workers) {
        peak = std::max(peak, w.load);
        total += w.load;
    }
    return total == 0 ? 1.0 : static_cast<double>(peak) * static_cast<double>(workers.size()) /
                                  static_cast<double>(total);
}

namespace {

struct Job {
    Tile tile;
    std::uint16_t worker;
};

bool earlier(const Job& a, const Job& b) noexcept {
    if (a.tile.size() != b.tile.size()) {
        return a.tile.size() > b.tile.size();
    }
    if (a.tile.expert != b.tile.expert) {
        return a.tile.expert < b.tile.expert;
    }
    return a.tile.begin < b.tile.begin;
}

} // namespace

PlanResult LoadBalancedBucketPlanner::plan(const Buckets& b, std::span<Worker> workers,
                                           std::span<Tile> tile_storage, Tiling tiling) noexcept {
    if (workers.empty() || workers.size() > max_workers) {
        return {Status::invalid_workers, {}};
    }
    if (!detail::valid_directory(b)) {
        return {Status::invalid_buckets, {}};
    }

    const auto target = static_cast<std::uint32_t>(tiles_per_worker * workers.size());
    const auto total = b.expert_offsets.back();
    const auto cap = tiling == Tiling::balanced ? (total + target - 1) / target : total;
    // For each nonempty bucket, ceil(length / cap) < 1 + length / cap.
    // Summing gives at most active_experts.size() + target jobs.
    std::array<Job, max_tiles> jobs;
    std::size_t count = 0;
    for (const auto e : b.active_experts) {
        const auto length = b.bucket_len(e);
        const auto pieces = (length + cap - 1) / cap;
        const auto base = length / pieces;
        const auto extra = length % pieces;
        auto begin = b.expert_offsets[e];
        for (std::uint32_t p = 0; p < pieces; ++p) {
            const auto end = begin + base + (p < extra);
            jobs[count++] = {{e, begin, end}, 0};
            begin = end;
        }
    }
    if (count > tile_storage.size()) {
        return {Status::insufficient_storage, {}};
    }

    // Visit the longest jobs first and pop the least-loaded worker. Both
    // comparisons include a unique final key, independent of heap layout.
    std::sort(jobs.begin(), jobs.begin() + count, earlier);
    std::array<std::uint16_t, max_workers> heap;
    for (std::uint16_t id = 0; id < workers.size(); ++id) {
        workers[id] = {};
        heap[id] = id;
    }
    const auto busier = [workers](std::uint16_t a, std::uint16_t b_id) {
        const auto x = workers[a].load;
        const auto y = workers[b_id].load;
        return x == y ? a > b_id : x > y;
    };
    const auto heap_end = heap.begin() + workers.size();
    // Ascending worker IDs already form the initial min-heap of zero loads.
    for (auto& job : std::span(jobs).first(count)) {
        std::pop_heap(heap.begin(), heap_end, busier);
        job.worker = heap[workers.size() - 1];
        auto& w = workers[job.worker];
        w.load += job.tile.size();
        ++w.tile_count;
        std::push_heap(heap.begin(), heap_end, busier);
    }

    std::uint32_t first = 0;
    for (auto& w : workers) {
        w.first_tile = first;
        first += w.tile_count;
        w.tile_count = 0;
    }
    for (const auto& job : std::span(jobs).first(count)) {
        auto& w = workers[job.worker];
        tile_storage[w.first_tile + w.tile_count++] = job.tile;
    }
    return {Status::ok, {workers, tile_storage.first(count)}};
}

} // namespace prefill
