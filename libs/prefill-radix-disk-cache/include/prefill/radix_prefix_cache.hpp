#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace prefill {

using Token = std::uint32_t;
using Tokens = std::span<const Token>;

enum class Residency { InRam, OnDisk, Evicted };

struct CacheConfig {
    std::size_t ram_budget;
    std::size_t disk_budget;
    std::filesystem::path slab_path;
    std::size_t page_bytes = sizeof(Token);
};

struct DiskExtent {
    std::uint64_t file_offset;
    std::size_t byte_len;
    bool operator==(const DiskExtent&) const = default;
};

struct Match {
    std::size_t ram_hit_tokens = 0;
    std::size_t disk_hit_tokens = 0;
    std::size_t miss_tokens = 0;
    [[nodiscard]] std::size_t hits() const noexcept { return ram_hit_tokens + disk_hit_tokens; }
    bool operator==(const Match&) const = default;
};

struct RestorePlan : Match {
    std::vector<DiskExtent> disk_read_extents;
    bool operator==(const RestorePlan&) const = default;
};

struct CacheStats {
    std::size_t nodes = 0;
    std::size_t ram_pages = 0;
    std::size_t disk_pages = 0;
    std::size_t pinned_ram_pages = 0;
    std::size_t pinned_disk_pages = 0;
    std::uint64_t demoted_pages = 0;
    std::uint64_t promoted_pages = 0;
    std::uint64_t evicted_pages = 0;
};

class CorruptionError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

[[nodiscard]] std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept;

// Single-threaded. Each token on a path owns one immutable page.
// A nonzero disk budget requires an exclusive, disposable slab path.
class RadixPrefixCache {
    struct Impl;
    struct Node;

public:
    class Pin {
    public:
        Pin() noexcept = default;
        Pin(const Pin&) = delete;
        Pin& operator=(const Pin&) = delete;
        Pin(Pin&& other) noexcept;
        Pin& operator=(Pin&& other) noexcept;
        ~Pin();
        void reset() noexcept;
        [[nodiscard]] std::size_t size() const noexcept { return length_; }

    private:
        friend class RadixPrefixCache;
        Pin(std::shared_ptr<Impl> owner, Node* end, std::size_t length) noexcept;
        std::shared_ptr<Impl> owner_;
        Node* end_ = nullptr;
        std::size_t length_ = 0;
    };

    explicit RadixPrefixCache(CacheConfig config);
    RadixPrefixCache(const RadixPrefixCache&) = delete;
    RadixPrefixCache& operator=(const RadixPrefixCache&) = delete;
    RadixPrefixCache(RadixPrefixCache&&) noexcept = default;
    RadixPrefixCache& operator=(RadixPrefixCache&&) noexcept = default;

    // Returns the total prefix length retained, including pre-existing hits.
    std::size_t insert(Tokens tokens, std::span<const std::byte> pages);
    // Convenience for page_bytes == sizeof(Token), using the native token bytes.
    std::size_t insert(Tokens tokens);

    [[nodiscard]] Match match(Tokens tokens) noexcept;
    [[nodiscard]] RestorePlan match_and_plan_restore(Tokens tokens);
    // Clears and reuses the caller's extent storage.
    void match_and_plan_restore(Tokens tokens, RestorePlan& plan);

    // Copies the matched prefix in token order, verifying every disk page.
    // Passing a plan also checks that its counts and physical extents still apply.
    Match restore(Tokens tokens, std::span<std::byte> output);
    Match restore(Tokens tokens, const RestorePlan& plan, std::span<std::byte> output);
    // Verifies and promotes as much of the hit as fits. Returns RAM prefix length.
    std::size_t promote(Tokens tokens);
    [[nodiscard]] Pin pin(Tokens tokens);

    // Observers leave LRU order unchanged. Residency refers to the final token.
    [[nodiscard]] Residency residency(Tokens tokens) const noexcept;
    [[nodiscard]] CacheStats stats() const noexcept;
    [[nodiscard]] bool check_invariants() const;

private:
    std::shared_ptr<Impl> impl_;
};

} // namespace prefill
