// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string_view>

namespace moe_cache {

using Expert = std::size_t;
using Count = std::uint64_t;
inline constexpr std::size_t no_slot = std::numeric_limits<std::size_t>::max();

enum class Policy { lru, lfu_aging, arc, w_tinylfu, pinned_hot_arc };
inline constexpr std::array policies{Policy::lru, Policy::lfu_aging, Policy::arc,
                                     Policy::w_tinylfu, Policy::pinned_hot_arc};
std::string_view name(Policy policy);

struct Budget {
    std::size_t vram{};
    std::size_t ram{};
    bool operator==(const Budget&) const = default;
};

enum class Tier { vram, ram, nvme };
struct Location {
    Tier tier{Tier::nvme};
    std::size_t slot{no_slot};
    bool operator==(const Location&) const = default;
};

// Counts refer to the batch-entry state, once per distinct expert.
struct Batch {
    std::size_t vram{};
    std::size_t ram{};
    std::size_t nvme{};
    std::size_t unique() const noexcept { return vram + ram + nvme; }
    bool operator==(const Batch&) const = default;
};

class LayerCache {
public:
    LayerCache(std::size_t experts, Budget budget, Policy policy,
               std::span<const Count> frequencies = {});
    ~LayerCache();
    LayerCache(LayerCache&&) noexcept;
    LayerCache& operator=(LayerCache&&) noexcept;
    LayerCache(const LayerCache&) = delete;
    LayerCache& operator=(const LayerCache&) = delete;

    // Invalid IDs throw before any mutation. A valid access allocates nothing.
    Batch access(std::span<const Expert> route);
    Location locate(Expert id) const;
    std::size_t experts() const noexcept;
    Budget capacity() const noexcept;
    Budget used() const noexcept;
    bool valid() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace moe_cache
