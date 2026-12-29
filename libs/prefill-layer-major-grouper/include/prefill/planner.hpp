#pragma once

#include "prefill/grouper.hpp"

namespace prefill {

enum class Tiling { whole_experts, balanced };

// A contiguous interval of grouped rows. Waves are indexed independently
// within each worker's queue, so workers need no intermediate barriers.
struct Tile {
    std::uint16_t expert;
    std::uint32_t begin;
    std::uint32_t end;

    [[nodiscard]] constexpr std::uint32_t size() const noexcept { return end - begin; }
    bool operator==(const Tile&) const = default;
};

struct Worker {
    std::uint32_t first_tile;
    std::uint32_t tile_count;
    std::uint32_t load;
    bool operator==(const Worker&) const = default;
};

struct Plan {
    std::span<const Worker> workers;
    std::span<const Tile> tiles;

    [[nodiscard]] constexpr std::span<const Tile> for_worker(std::size_t id) const noexcept {
        const auto& worker = workers[id];
        return tiles.subspan(worker.first_tile, worker.tile_count);
    }
    [[nodiscard]] std::size_t wave_count() const noexcept;
    [[nodiscard]] double imbalance() const noexcept;
};

struct PlanResult {
    Status status;
    Plan plan;
};

class LoadBalancedBucketPlanner {
public:
    static constexpr std::size_t max_workers = 256;
    static constexpr std::size_t tiles_per_worker = 8;
    static constexpr std::size_t max_tiles = max_experts + tiles_per_worker * max_workers;

    // The worker span sets the worker count. A successful plan borrows the
    // entire worker span and the used prefix of tile_storage.
    [[nodiscard]] static PlanResult plan(const Buckets& buckets, std::span<Worker> workers,
                                         std::span<Tile> tile_storage,
                                         Tiling tiling = Tiling::balanced) noexcept;
};

} // namespace prefill
