// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace paged_kv {

using Token = std::uint32_t;
using PhysicalPageId = std::uint32_t;

struct BlockHash128 {
    std::uint64_t lo{};
    std::uint64_t hi{};
    bool operator==(const BlockHash128&) const = default;
};

enum class Backend { Auto, Scalar, AVX2 };
[[nodiscard]] bool avx2_available() noexcept;

class BlockHasher {
public:
    // Auto and AVX2 both fall back to Scalar on unsupported builds or CPUs.
    explicit BlockHasher(Backend backend = Backend::Auto) noexcept;
    [[nodiscard]] Backend backend() const noexcept;

    // Start a chain with {}. Throws std::invalid_argument for a non-page length.
    [[nodiscard]] BlockHash128 hash(BlockHash128 parent, std::span<const Token> tokens,
                                    std::uint64_t salt = 0) const;

private:
    using Kernel = BlockHash128 (*)(BlockHash128, std::span<const Token>, std::uint64_t) noexcept;
    Kernel kernel_;
};

// The id distinguishes resident prefixes even when their entire hashes collide.
// Use {} for the root and the returned PageRef::prefix for each child.
struct Prefix {
    BlockHash128 hash{};
    std::uint64_t id{};
};

// A borrowed view. Keep the tokens alive through the operation using this key.
struct BlockKey {
    BlockHash128 hash;
    std::span<const Token> tokens;
    std::uint64_t parent_id{};
    std::uint64_t salt{};
};

struct PageRef {
    Prefix prefix;
    PhysicalPageId page;
    std::uint32_t ref_count;
};

enum class InsertStatus { Inserted, Retained, Full, InvalidKey, Overflow };
struct InsertResult {
    InsertStatus status;
    PageRef entry; // Valid on Inserted or Retained.
};

// By default the index copies and compares tokens. Supply a verifier to compare
// against immutable, caller-owned pages instead. It must compare the entire page.
struct TokenVerifier {
    bool (*matches)(const void*, PhysicalPageId, std::span<const Token>) noexcept = nullptr;
    const void* context = nullptr;
};

class PrefixHashIndex {
public:
    PrefixHashIndex(std::size_t capacity, std::size_t page_tokens, TokenVerifier verifier = {},
                    Backend backend = Backend::Auto);
    ~PrefixHashIndex();
    PrefixHashIndex(const PrefixHashIndex&) = delete;
    PrefixHashIndex& operator=(const PrefixHashIndex&) = delete;

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t page_tokens() const noexcept { return page_tokens_; }

    // A wrong-sized span yields an invalid key rejected by all operations.
    [[nodiscard]] BlockKey make_key(Prefix parent, std::span<const Token> tokens,
                                    std::uint64_t salt = 0) const noexcept;
    // An exact duplicate acquires a reference to its original physical page.
    [[nodiscard]] InsertResult insert(BlockKey key, PhysicalPageId page) noexcept;
    [[nodiscard]] std::optional<PageRef> lookup(BlockKey key) const noexcept;
    // Drop one reference. Returns false on miss. The last release removes the key.
    bool release(BlockKey key) noexcept;

    // Read-only. Stops at the first miss, partial page, or end of out_pages.
    [[nodiscard]] std::size_t match_longest_prefix(std::span<const Token> tokens,
                                                   std::span<PhysicalPageId> out_pages,
                                                   std::uint64_t salt = 0) const noexcept;

private:
    struct Slot;
    struct Record;
    struct Probe;
    [[nodiscard]] Probe probe(BlockKey key) const noexcept;
    [[nodiscard]] PageRef entry(const Slot& slot) const noexcept;
    [[nodiscard]] std::uint32_t next(std::uint32_t pos) const noexcept;
    [[nodiscard]] Token* page_data(std::uint32_t record) const noexcept;

    BlockHasher hasher_;
    TokenVerifier verifier_;
    std::uint32_t capacity_;
    std::uint32_t size_{};
    std::size_t page_tokens_;
    std::uint64_t last_id_{};
    std::uint32_t free_head_;
    std::unique_ptr<Slot[]> slots_;
    std::unique_ptr<Record[]> records_;
    std::unique_ptr<Token[]> tokens_;
};

} // namespace paged_kv
