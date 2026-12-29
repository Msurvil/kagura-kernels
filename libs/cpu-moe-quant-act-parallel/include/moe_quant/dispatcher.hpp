#pragma once

#include "moe_quant/quant.hpp"

#include <memory>

namespace moe_quant {

inline constexpr std::size_t max_tokens = 64;
inline constexpr std::size_t min_hidden = 2048;
inline constexpr std::size_t max_hidden = 8192;
inline constexpr std::size_t parallel_threshold = 8192;

struct CacheKey {
    std::uint64_t layer_id;
    std::uint64_t step_id;
    std::uint64_t token_mask;
    bool operator==(const CacheKey&) const = default;
};

struct DispatchStats {
    std::uint64_t quantized_batches;
    std::uint64_t cache_hits;
    std::size_t last_workers; // includes caller, zero on cache hit
};

namespace detail {
struct BlockChunk;
}

// Non-owning. A new quantization on the same dispatcher overwrites this view.
class BatchView {
public:
    [[nodiscard]] std::size_t tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::size_t hidden() const noexcept { return hidden_; }
    [[nodiscard]] std::size_t blocks_per_row() const noexcept {
        return (hidden_ + block_size - 1) / block_size;
    }
    [[nodiscard]] std::size_t chunks_per_row() const noexcept {
        return (blocks_per_row() + blocks_per_chunk - 1) / blocks_per_chunk;
    }
    [[nodiscard]] std::span<const Block32> chunk(std::size_t token, std::size_t index) const;
    [[nodiscard]] const Block32& block(std::size_t token, std::size_t index) const;

private:
    friend class ParallelQuantDispatcher;
    BatchView(const detail::BlockChunk* data, std::size_t tokens, std::size_t hidden)
        : data_(data), tokens_(tokens), hidden_(hidden) {}

    const detail::BlockChunk* data_;
    std::size_t tokens_;
    std::size_t hidden_;
};

class ParallelQuantDispatcher {
public:
    // The caller is one of the requested threads. All storage is reserved here.
    explicit ParallelQuantDispatcher(std::size_t threads, Backend backend = Backend::automatic);
    ~ParallelQuantDispatcher();
    ParallelQuantDispatcher(const ParallelQuantDispatcher&) = delete;
    ParallelQuantDispatcher& operator=(const ParallelQuantDispatcher&) = delete;

    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] DispatchStats stats() const;
    void invalidate_cache();

    // Contiguous row-major input of exactly tokens * hidden elements.
    [[nodiscard]] BatchView quantize(std::span<const float> input,
                                     std::size_t tokens, std::size_t hidden);
    [[nodiscard]] BatchView quantize(std::span<const BFloat16> input,
                                     std::size_t tokens, std::size_t hidden);

    // The key identifies the contents of the compact batch across experts.
    [[nodiscard]] BatchView quantize_cached(CacheKey key, std::span<const float> input,
                                            std::size_t tokens, std::size_t hidden);
    [[nodiscard]] BatchView quantize_cached(CacheKey key, std::span<const BFloat16> input,
                                            std::size_t tokens, std::size_t hidden);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace moe_quant
