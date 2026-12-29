#pragma once

#include "longctx/scoring.hpp"

#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace longctx {

using SequenceId = std::uint64_t;

struct KvPage {
    std::span<const float> keys;
    std::span<const float> values;
    std::size_t tokens;
};

struct ArenaStats {
    std::size_t sequences;
    std::size_t live_tokens;
    std::size_t live_pages;
    std::size_t reserved_bytes;
    std::size_t peak_bytes;
    std::uint64_t allocated_bytes;
    std::uint64_t reclaimed_bytes;
};

class ElasticKvArena {
    struct Sequence {
        std::vector<std::size_t> pages;
        std::size_t tokens = 0;
        bool idle = false;
    };

    struct Slot {
        Sequence* owner = nullptr;
        std::size_t logical = 0;
    };

public:
    // A read lease pins all pages. Release it before calling the arena again
    // from the same thread. Page spans may only be used during this lease.
    class ReadView {
    public:
        ReadView(const ReadView&) = delete;
        ReadView& operator=(const ReadView&) = delete;
        std::size_t size() const noexcept { return sequence_.tokens; }
        std::size_t dimension() const noexcept { return arena_.dimension_; }
        std::size_t pages() const noexcept { return sequence_.pages.size(); }
        KvPage page(std::size_t id) const;

    private:
        friend class ElasticKvArena;
        ReadView(const ElasticKvArena& arena, SequenceId id);
        std::shared_lock<std::shared_mutex> lock_;
        const ElasticKvArena& arena_;
        const Sequence& sequence_;
    };

    explicit ElasticKvArena(std::size_t dimension, std::size_t pages_per_slab = 16);
    std::size_t dimension() const noexcept { return dimension_; }
    std::size_t page_bytes() const noexcept { return page_floats_ * sizeof(float); }

    void create(SequenceId id);
    void resize(SequenceId id, std::size_t tokens);
    void write(SequenceId id, std::size_t first, std::span<const float> keys,
               std::span<const float> values);
    ReadView read(SequenceId id) const { return ReadView(*this, id); }
    void set_idle(SequenceId id, bool idle = true);
    void release(SequenceId id);
    std::size_t evict_idle();
    std::size_t compact();
    void drain();
    ArenaStats stats() const;

private:
    float* data(std::size_t slot) const noexcept;
    void ensure_free(std::size_t pages);
    void shrink(Sequence& sequence, std::size_t tokens) noexcept;
    std::size_t compact_locked() noexcept;

    const std::size_t dimension_, slab_pages_, page_floats_, slab_bytes_;
    mutable std::shared_mutex mutex_;
    // Pointers to map elements survive rehash. A slot is detached before erasure.
    std::unordered_map<SequenceId, Sequence> sequences_;
    std::vector<std::unique_ptr<float[]>> slabs_;
    std::vector<Slot> slots_;
    std::vector<std::size_t> free_;
    std::size_t live_tokens_ = 0, peak_ = 0;
    std::uint64_t allocated_ = 0, reclaimed_ = 0;
};

} // namespace longctx
