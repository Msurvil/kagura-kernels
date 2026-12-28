#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace spec_kv {

using PageId = std::uint32_t;
inline constexpr PageId kInvalidPage = std::numeric_limits<PageId>::max();
inline constexpr std::size_t kMaxPageTokens = 32U;

struct PoolAudit {
    bool ok{false};
    std::size_t total_pages{0U};
    std::size_t free_pages{0U};
    std::size_t in_tree_pages{0U};
    std::size_t active_unshared_pages{0U};
    std::size_t pinned_only_pages{0U};
    std::size_t allocated_pages{0U};
    std::size_t lru_pages{0U};
};

class PagePool final {
public:
    using EvictionCallback = bool (*)(PageId page, void* context);

    PagePool(std::size_t page_count, std::size_t page_size);
    ~PagePool();
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;
    PagePool(PagePool&&) = delete;
    PagePool& operator=(PagePool&&) = delete;

    [[nodiscard]] std::size_t page_count() const noexcept { return page_count_; }
    [[nodiscard]] std::size_t page_size() const noexcept { return page_size_; }
    [[nodiscard]] std::size_t free_pages() const noexcept { return free_top_; }
    [[nodiscard]] std::size_t allocated_pages() const noexcept {
        return page_count_ - free_top_;
    }
    [[nodiscard]] std::size_t pinned_pages() const noexcept;
    [[nodiscard]] std::size_t evictable_pages() const noexcept;

    [[nodiscard]] PageId allocate_active() noexcept;
    [[nodiscard]] PageId allocate_tree() noexcept;
    bool retain_active(PageId page) noexcept;
    bool release_active(PageId page) noexcept;
    bool retain_tree(PageId page) noexcept;
    bool release_tree(PageId page) noexcept;
    bool pin(PageId page) noexcept;
    bool unpin(PageId page) noexcept;
    void touch(PageId page) noexcept;

    // Only an unpinned, individually owned, uncached frame may be changed.
    [[nodiscard]] bool write_token(PageId page, std::size_t offset, std::uint32_t token) noexcept;
    [[nodiscard]] std::uint32_t read_token(PageId page, std::size_t offset) const noexcept;
    [[nodiscard]] bool copy_tokens(PageId destination, PageId source, std::size_t count) noexcept;

    [[nodiscard]] std::uint32_t active_ref_count(PageId page) const noexcept;
    [[nodiscard]] std::uint32_t tree_ref_count(PageId page) const noexcept;
    [[nodiscard]] std::uint32_t ref_count(PageId page) const noexcept;
    [[nodiscard]] std::uint32_t pin_count(PageId page) const noexcept;
    [[nodiscard]] bool can_write_exclusive(PageId page) const noexcept;
    [[nodiscard]] bool is_allocated(PageId page) const noexcept;

    void set_eviction_callback(EvictionCallback callback, void* context) noexcept;
    bool evict_one() noexcept;
    std::size_t evict_cold(std::size_t limit) noexcept;

    [[nodiscard]] PoolAudit audit_invariants() const noexcept;
    [[nodiscard]] bool verify_invariants() const noexcept;

private:
    friend class PrefixRadixTree;
    enum class Role { standalone, leaf, internal };
    struct PageFrame {
        Role role{Role::standalone};
        bool allocated{false};
        std::uint32_t active_refs{0U};
        std::uint32_t tree_refs{0U};
        std::uint32_t pins{0U};
        PageId lru_prev{kInvalidPage};
        PageId lru_next{kInvalidPage};
        std::array<std::uint32_t, kMaxPageTokens> tokens{};
    };

    [[nodiscard]] bool valid(PageId page) const noexcept;
    [[nodiscard]] static bool eligible(const PageFrame& frame) noexcept;
    [[nodiscard]] bool writable(PageId page) const noexcept;
    void mark_cached(PageId page, bool internal) noexcept;
    void lru_remove(PageId page) noexcept;
    void lru_add(PageId page) noexcept;
    void reclaim_if_unowned(PageId page) noexcept;
    void initialize_frame(PageId page) noexcept;

    std::size_t page_count_{0U};
    std::size_t page_size_{0U};
    std::unique_ptr<PageFrame[]> frames_{};
    std::unique_ptr<PageId[]> free_stack_{};
    std::unique_ptr<bool[]> audit_seen_{};
    std::size_t free_top_{0U};
    PageId lru_head_{kInvalidPage};
    PageId lru_tail_{kInvalidPage};
    EvictionCallback eviction_callback_{nullptr};
    void* eviction_context_{nullptr};
};

}  // namespace spec_kv
