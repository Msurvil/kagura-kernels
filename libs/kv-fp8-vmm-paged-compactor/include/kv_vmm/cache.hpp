// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace kv_vmm {

inline constexpr std::size_t page_size = 16;
inline constexpr std::size_t max_context = 128 * 1024;
using Token = std::uint32_t;
using SlotId = std::uint32_t;
using Byte = std::uint8_t;

enum class Backend { host, cuda };
enum class Layout { tail_only, by_id };

struct Config {
    std::size_t max_vram_bytes = 0;
    std::size_t kv_width = 128; // Number of FP8 bytes in each of K and V per token.
    std::size_t slab_pages = 64;
    Backend backend = Backend::host;
};

struct BudgetExceeded : std::runtime_error {
    BudgetExceeded() : std::runtime_error("no whole slab fits in max_vram_bytes") {}
};

struct Page {
    std::size_t id;
    std::uint64_t generation;
    bool operator==(const Page&) const = default;
};

struct Stats {
    std::size_t live_pages;
    std::size_t references;
    std::size_t capacity_pages;
    std::size_t slab_bytes;
    std::size_t committed_bytes;
    std::size_t peak_committed_bytes;
};

struct Compaction {
    std::size_t copies = 0;
    std::size_t swaps = 0;
    std::size_t cycles = 0;
    std::size_t released_bytes = 0;
};

// Low-level, externally synchronized. A Page belongs to its issuing pool.
// Handles survive physical relocation. Writes require exclusive ownership.
class PagePool {
public:
    explicit PagePool(Config config);
    ~PagePool();
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;

    [[nodiscard]] Page allocate();
    [[nodiscard]] Page clone(Page source);
    void retain(Page page);
    void release(Page page);
    std::size_t refcount(Page page) const;
    std::size_t frame(Page page) const;
    std::size_t page_bytes() const;

    void write(Page page, std::size_t offset, std::span<const Byte> bytes);
    void read(Page page, std::size_t offset, std::span<Byte> out) const;
    Compaction compact(Layout layout = Layout::tail_only);
    Stats stats() const;
    bool verify_invariants() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Operations are serialized, including compaction and reads. Only live slots
// participate in matching. Prefix lookup creates a new slot even on a miss.
class Cache {
public:
    explicit Cache(Config config);
    ~Cache();
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    void create(SlotId slot);
    std::size_t share_prefix(SlotId slot, std::span<const Token> tokens);
    void fork(SlotId source, SlotId destination);
    void append(SlotId slot, Token token, std::span<const Byte> kv);
    void unshare(SlotId slot, std::size_t page_index);
    void evict(SlotId slot);

    std::size_t size(SlotId slot) const;
    Page page(SlotId slot, std::size_t page_index) const;
    std::size_t refcount(Page page) const;
    std::vector<Byte> read(SlotId slot, std::size_t token_index) const;
    Compaction compact(Layout layout = Layout::tail_only);
    Stats stats() const;
    bool verify_invariants() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// True when a compatible CUDA device with VMM support is selected.
bool cuda_available() noexcept;

} // namespace kv_vmm
