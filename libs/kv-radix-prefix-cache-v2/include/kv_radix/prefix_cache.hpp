// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace kv_radix {

using TenantId = std::uint64_t;
using PageId = std::uint64_t;
using Tick = std::uint64_t;
using Token = std::uint32_t;

struct NamespaceId {
    TenantId tenant_id;
    std::uint64_t adapter_id;
    bool operator==(const NamespaceId&) const = default;
};

struct TenantPolicy {
    std::size_t min_reserved_pages = 0;
    std::size_t max_pages = std::numeric_limits<std::size_t>::max();
    std::uint16_t priority_weight = 1;
};

struct Config {
    std::size_t capacity_pages;
    std::size_t tokens_per_page = 1;
    std::size_t shard_count = 16;
    std::map<TenantId, TenantPolicy> tenants{};
};

struct EntryOptions {
    std::optional<Tick> expires_at{}; // Exclusive deadline. Empty means unlimited.
    std::uint16_t priority_weight = 1; // Applied to newly admitted pages.
};

enum class InsertResult { inserted, refreshed, invalid_input, expired, conflict, no_space };
enum class ReleaseReason { eviction, expiration, shutdown };

struct Release {
    NamespaceId ns;
    PageId page_id;
    ReleaseReason reason;
    bool operator==(const Release&) const = default;
};

// Called outside cache locks. Must be thread-safe and must not throw.
using ReleaseCallback = std::function<void(Release)>;

struct Stats {
    std::size_t live_pages;
    std::size_t retired_pages; // Detached, still charged until the last lease ends.
    Tick now_tick;
};

namespace detail {
struct State;
struct Page;
} // namespace detail

// A move-only pin on the entire matched prefix. May outlive the cache.
class Lease {
public:
    Lease() noexcept = default;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&&) noexcept;
    Lease& operator=(Lease&&) noexcept;
    ~Lease();

    void reset() noexcept;
    [[nodiscard]] std::span<const PageId> pages() const & noexcept { return ids_; }
    std::span<const PageId> pages() const && = delete;
    [[nodiscard]] std::size_t matched_tokens() const noexcept;
    explicit operator bool() const noexcept { return tail_ != nullptr; }

private:
    friend class PrefixCache;
    std::shared_ptr<detail::State> state_;
    std::vector<PageId> ids_;
    detail::Page* tail_ = nullptr;
};

class PrefixCache {
public:
    explicit PrefixCache(Config config, ReleaseCallback release);
    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;
    ~PrefixCache();

    // Longest complete-page prefix. Any partial final block is ignored.
    [[nodiscard]] Lease lookup(NamespaceId ns, std::span<const Token> tokens) const;

    // Supply the full path, including matching IDs for already cached blocks.
    // Only an inserted result transfers ownership of the new suffix.
    [[nodiscard]] InsertResult insert(NamespaceId ns, std::span<const Token> tokens,
                                      std::span<const PageId> ids, EntryOptions options = {});

    // Advances the monotonic watermark and detaches deadlines <= now_tick.
    std::size_t expire_before(Tick now_tick);
    // Reclaims up to count unpinned pages, respecting all tenant floors.
    std::size_t evict(std::size_t count = 1);

    [[nodiscard]] Stats stats() const;
    [[nodiscard]] std::size_t tenant_pages(TenantId tenant_id) const;
    [[nodiscard]] bool verify_invariants() const;

private:
    std::shared_ptr<detail::State> state_;
};

} // namespace kv_radix
