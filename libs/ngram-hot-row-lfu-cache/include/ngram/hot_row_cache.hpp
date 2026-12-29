#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ngram {

using RowId = std::uint64_t;

enum class Policy { lfu, w_tinylfu };

struct Config {
    std::size_t budget_bytes = 0;
    std::size_t row_bytes = 0;
    std::size_t shards = 16;
    Policy policy = Policy::w_tinylfu;
    // Lookups per shard between halvings. Zero selects ten times shard capacity.
    std::uint64_t aging_interval = 0;
};

struct RowInput {
    RowId id;
    std::span<const std::byte> bytes;
};

// A busy write leaves the cache unchanged because its target or victim is pinned.
enum class InsertResult { inserted, updated, busy };

namespace detail {
struct Shard;
}

// A view pins one immutable row. Release it before destroying its cache.
class RowView {
public:
    RowView() noexcept = default;
    ~RowView() { reset(); }
    RowView(const RowView&) = delete;
    RowView& operator=(const RowView&) = delete;
    RowView(RowView&& other) noexcept;
    RowView& operator=(RowView&& other) noexcept;

    [[nodiscard]] const std::byte* data() const noexcept { return data_; }
    [[nodiscard]] explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

private:
    friend class HotRowCache;
    const std::byte* data_ = nullptr;
    std::atomic_size_t* pins_ = nullptr;
    std::size_t link_ = 0; // Temporary chain used only inside lookup_batch.
};

class HotRowCache {
public:
    static constexpr std::size_t alignment = 64;
    static constexpr std::size_t max_shards = 256;

    explicit HotRowCache(Config config);
    ~HotRowCache();
    HotRowCache(const HotRowCache&) = delete;
    HotRowCache& operator=(const HotRowCache&) = delete;

    // Includes the cache object, metadata, alignment padding and payloads.
    // Ignores config.budget_bytes. Throws on invalid shapes or size overflow.
    [[nodiscard]] static std::size_t required_bytes(Config config, std::size_t rows_per_shard);
    [[nodiscard]] std::size_t memory_bytes() const noexcept { return memory_bytes_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t row_bytes() const noexcept { return config_.row_bytes; }

    [[nodiscard]] RowView lookup(RowId id);
    // Both outputs need at least ids.size() elements. Replaces the first
    // ids.size() views and returns the number of distinct first-miss indices.
    // Output buffers must be disjoint from one another and the input.
    [[nodiscard]] std::size_t lookup_batch(std::span<const RowId> ids,
                                          std::span<RowView> views,
                                          std::span<std::size_t> miss_indices);

    [[nodiscard]] InsertResult insert(RowId id, std::span<const std::byte> bytes);
    // Applies inputs in order. The optional results span receives one status
    // per input. The return value counts successful writes, including updates.
    [[nodiscard]] std::size_t insert_batch(std::span<const RowInput> rows,
                                          std::span<InsertResult> results = {});

private:
    Config config_;
    std::size_t memory_bytes_;
    std::size_t capacity_;
    detail::Shard* shards_;

    void find_and_pin(detail::Shard& shard, RowId id, std::uint64_t hash,
                      RowView& view, std::size_t count);
    InsertResult write(RowId id, std::span<const std::byte> bytes);
};

} // namespace ngram
