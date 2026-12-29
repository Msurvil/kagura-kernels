// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

namespace wddm {

struct GraphKey {
    std::uint32_t batch_m{};
    std::uint32_t seq_bucket{};
    std::uint64_t active_mask{};
    std::uint64_t adapter_epoch{};

    constexpr bool operator==(const GraphKey&) const noexcept = default;
};

using GraphHandle = void*;

struct GraphInfo {
    GraphHandle handle{};
    std::uint64_t estimated_vram_bytes{};
    bool pinned{};
};

struct CacheStats {
    std::uint64_t hits{};
    std::uint64_t misses{};
    std::uint64_t evictions{};
    std::size_t live_instantiations{};
    std::size_t pinned_count{};
    std::uint64_t live_vram_bytes{};
    std::uint64_t pinned_vram_bytes{};
    std::uint64_t max_graph_vram_bytes{};

    [[nodiscard]] constexpr double hit_rate() const noexcept {
        const auto total = static_cast<double>(hits) + static_cast<double>(misses);
        return total == 0.0 ? 0.0 : static_cast<double>(hits) / total;
    }
};

enum class InsertResult { inserted, null_handle, duplicate_key, insufficient_space };

// Single-owner cache. Serialize access and keep the callback context alive through
// destruction. Callbacks must not mutate the cache or throw.
class GraphCache final {
public:
    using Destroy = void (*)(void* context, GraphHandle handle) noexcept;

    GraphCache(std::size_t capacity, std::uint64_t max_graph_vram_bytes,
               Destroy destroy, void* context = nullptr);
    ~GraphCache() noexcept;

    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;
    GraphCache(GraphCache&&) = delete;
    GraphCache& operator=(GraphCache&&) = delete;

    // Returns a borrowed handle or nullptr. Only lookup and get_or_create count requests.
    [[nodiscard]] GraphHandle lookup(const GraphKey& key) noexcept;
    [[nodiscard]] std::optional<GraphInfo> peek(const GraphKey& key) const noexcept;

    // Transfer a uniquely owned handle only on success. Rejection changes nothing.
    [[nodiscard]] InsertResult insert(GraphKey key, GraphHandle handle,
                                      std::uint64_t estimated_vram_bytes,
                                      bool pinned = false) noexcept;

    // A hit preserves the original estimate and pin. On a miss, evict before calling
    // create(). Return a unique handle from create() to transfer ownership, or null
    // on failure. A null factory result leaves those evictions in effect.
    template<class Factory>
        requires std::is_nothrow_invocable_r_v<GraphHandle, Factory&>
    [[nodiscard]] GraphHandle get_or_create(GraphKey key, std::uint64_t estimated_vram_bytes,
                                            Factory&& create, bool pinned = false) noexcept {
        if (auto handle = lookup(key)) {
            return handle;
        }
        if (!make_room(estimated_vram_bytes)) {
            return nullptr;
        }
        GraphHandle handle = create();
        if (handle) {
            adopt(key, {handle, estimated_vram_bytes, pinned});
        }
        return handle;
    }

    // Unpinning places the entry at the most recently used end.
    [[nodiscard]] bool set_pinned(const GraphKey& key, bool pinned) noexcept;
    // Returns false without evicting anything if the pins alone exceed the limit.
    [[nodiscard]] bool set_budget(std::uint64_t max_graph_vram_bytes) noexcept;

    // Explicit removal also releases pinned handles. Counters survive clear().
    [[nodiscard]] bool erase(const GraphKey& key) noexcept;
    void clear() noexcept;
    [[nodiscard]] CacheStats stats() const noexcept { return stats_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return nodes_.size(); }

private:
    static constexpr std::size_t none = static_cast<std::size_t>(-1);
    static constexpr std::size_t deleted = none - 1;

    struct Node {
        GraphKey key{};
        GraphInfo info{};
        std::size_t slot{};
        std::size_t prev{none};
        std::size_t next{none}; // Also the free-list link when the handle is null.
    };

    [[nodiscard]] std::size_t find(const GraphKey& key) const noexcept;
    void index_node(std::size_t id) noexcept;
    void link_front(std::size_t id) noexcept;
    void unlink(std::size_t id) noexcept;
    void release(std::size_t id) noexcept;
    void evict_lru() noexcept;
    [[nodiscard]] bool make_room(std::uint64_t bytes) noexcept;
    void adopt(const GraphKey& key, GraphInfo info) noexcept;

    Destroy destroy_;
    void* context_;
    std::vector<std::size_t> slots_;
    std::vector<Node> nodes_;
    std::size_t occupied_{}; // Live slots plus tombstones.
    std::size_t free_head_{none};
    std::size_t mru_{none};
    std::size_t lru_{none};
    CacheStats stats_{};
};

} // namespace wddm
