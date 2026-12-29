// SPDX-License-Identifier: MIT
#include "kv_vmm/cache.hpp"
#include "storage.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace kv_vmm {
namespace {

constexpr auto none = std::numeric_limits<std::size_t>::max();

std::size_t product(std::size_t a, std::size_t b) {
    if (!a || !b || a > none / b) {
        throw std::invalid_argument("invalid or overflowing page geometry");
    }
    return a * b;
}

template<class T>
void ensure_capacity(std::vector<T>& v, std::size_t count) {
    if (count > v.capacity()) {
        v.reserve(std::max(count, v.capacity() + v.capacity() / 2));
    }
}

class HostStorage final : public detail::Storage {
    std::size_t slab_bytes_ = 0;
    std::vector<std::unique_ptr<Byte[]>> slabs_;

    Byte* ptr(std::size_t offset) const {
        return slabs_[offset / slab_bytes_].get() + offset % slab_bytes_;
    }

public:
    std::size_t granularity() const override { return 1; }
    void reserve(std::size_t bytes, std::size_t) override { slab_bytes_ = bytes; }
    void grow() override {
        slabs_.push_back(std::make_unique_for_overwrite<Byte[]>(slab_bytes_));
    }
    void shrink() override { slabs_.pop_back(); }
    void zero(std::size_t offset, std::size_t bytes) override {
        std::memset(ptr(offset), 0, bytes);
    }
    void write(std::size_t offset, const void* src, std::size_t bytes) override {
        std::memcpy(ptr(offset), src, bytes);
    }
    void read(std::size_t offset, void* dst, std::size_t bytes) const override {
        std::memcpy(dst, ptr(offset), bytes);
    }
    void transfer(std::size_t dst, std::size_t src, std::size_t bytes, bool swap) override {
        if (swap) {
            std::swap_ranges(ptr(src), ptr(src) + bytes, ptr(dst));
        } else {
            std::memcpy(ptr(dst), ptr(src), bytes);
        }
    }
};

std::unique_ptr<detail::Storage> make_storage(Backend backend) {
    if (backend == Backend::host) return std::make_unique<HostStorage>();
#ifdef KV_VMM_HAS_CUDA
    if (backend == Backend::cuda) return detail::make_cuda_storage();
#endif
    throw std::invalid_argument("requested backend is unavailable");
}

void check_range(std::size_t offset, std::size_t bytes, std::size_t limit) {
    if (offset > limit || bytes > limit - offset) throw std::out_of_range("page bounds");
}

} // namespace

#ifndef KV_VMM_HAS_CUDA
bool cuda_available() noexcept { return false; }
#endif

struct PagePool::Impl {
    struct Record {
        std::size_t frame = none;
        std::size_t refs = 0;
        std::uint64_t generation = 0;
    };

    const Config config;
    const std::size_t page_bytes;
    std::unique_ptr<detail::Storage> storage;
    std::size_t slab_bytes;
    std::size_t committed = 0;
    std::size_t peak = 0;
    std::size_t references = 0;

    // IDs and their generations survive shrink. The inverse map covers only
    // committed frames. Both free stacks have space for every possible return.
    std::vector<Record> records;
    std::vector<std::size_t> owner;
    std::vector<std::size_t> free_ids;
    std::vector<std::size_t> free_frames;

    explicit Impl(Config c)
        : config(c), page_bytes(product(2 * page_size, c.kv_width)),
          storage(make_storage(c.backend)) {
        const auto raw = product(page_bytes, c.slab_pages);
        const auto granularity = storage->granularity();
        slab_bytes = product(1 + (raw - 1) / granularity, granularity);
        storage->reserve(slab_bytes, c.max_vram_bytes / slab_bytes);
    }

    std::size_t address(std::size_t frame) const {
        return (frame / config.slab_pages) * slab_bytes + (frame % config.slab_pages) * page_bytes;
    }

    const Record& checked(Page page) const {
        const auto& record = records.at(page.id);
        if (record.refs == 0 || record.generation != page.generation) {
            throw std::out_of_range("stale page");
        }
        return record;
    }

    std::size_t live() const { return records.size() - free_ids.size(); }

    void grow() {
        // Charge full slabs including driver padding. No speculative allocation.
        if (slab_bytes > config.max_vram_bytes - committed) throw BudgetExceeded();
        const auto old = owner.size();
        const auto count = old + config.slab_pages;
        ensure_capacity(owner, count);
        ensure_capacity(free_frames, count);
        ensure_capacity(records, count);
        ensure_capacity(free_ids, count);
        storage->grow();
        committed += slab_bytes;
        peak = std::max(peak, committed);
        owner.resize(count, none);
        for (auto i = count; i > old; --i) free_frames.push_back(i - 1);
        if (count > records.size()) {
            for (auto i = count; i > records.size(); --i) free_ids.push_back(i - 1);
            records.resize(count);
        }
    }

    Page acquire(std::size_t from = none) {
        if (references == none) throw std::overflow_error("reference count");
        if (free_frames.empty()) grow();
        const auto frame = free_frames.back();
        const auto id = free_ids.back();
        auto& record = records[id];
        if (record.generation == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("page generation");
        }
        if (from == none) {
            storage->zero(address(frame), page_bytes);
        } else {
            storage->transfer(address(frame), address(from), page_bytes, false);
        }
        free_frames.pop_back();
        free_ids.pop_back();
        owner[frame] = id;
        record.frame = frame;
        record.refs = 1;
        ++references;
        return {id, ++record.generation};
    }

    // Move into a hole or exchange occupied frames in place. Both variants use
    // constant scratch even if every page is live at the ceiling.
    void relocate(std::size_t dst, std::size_t src, Compaction& result) {
        const bool swap = owner[dst] != none;
        storage->transfer(address(dst), address(src), page_bytes, swap);
        std::swap(owner[dst], owner[src]);
        records[owner[dst]].frame = dst;
        if (swap) {
            records[owner[src]].frame = src;
            ++result.swaps;
        } else {
            ++result.copies;
        }
    }

    void canonicalize(Compaction& result) {
        std::vector<std::size_t> wanted;
        wanted.reserve(live());
        for (std::size_t id = 0; id < records.size(); ++id) {
            if (records[id].refs) wanted.push_back(id);
        }
        // Follow each open chain until its hole reaches the unused tail.
        for (std::size_t i = 0; i < wanted.size(); ++i) {
            if (owner[i] != none) continue;
            auto hole = i;
            while (hole < wanted.size()) {
                const auto src = records[wanted[hole]].frame;
                relocate(hole, src, result);
                hole = src;
            }
        }
        // Closed cycles of length k require k-1 exchanges. Follow the
        // displaced owner so each cycle is counted exactly once.
        for (std::size_t i = 0; i < wanted.size(); ++i) {
            if (owner[i] == wanted[i]) continue;
            ++result.cycles;
            auto pos = i;
            while (owner[pos] != wanted[pos]) {
                const auto src = records[wanted[pos]].frame;
                relocate(pos, src, result);
                pos = src;
            }
        }
    }

    void rebuild_free_frames() {
        free_frames.clear();
        for (auto i = owner.size(); i > 0; --i) {
            if (owner[i - 1] == none) free_frames.push_back(i - 1);
        }
    }

    Compaction compact(Layout layout) {
        Compaction result;
        const auto keep = (live() + config.slab_pages - 1) / config.slab_pages;
        const auto target = keep * config.slab_pages;
        if (layout == Layout::tail_only && target == owner.size()) return result;
        try {
            if (layout == Layout::by_id) {
                canonicalize(result);
            } else {
                std::size_t hole = 0;
                for (auto src = target; src < owner.size(); ++src) {
                    if (owner[src] == none) continue;
                    while (owner[hole] != none) ++hole;
                    relocate(hole, src, result);
                }
            }
            while (owner.size() > target) {
                storage->shrink();
                owner.resize(owner.size() - config.slab_pages);
                committed -= slab_bytes;
                result.released_bytes += slab_bytes;
            }
        } catch (...) {
            rebuild_free_frames();
            throw;
        }
        rebuild_free_frames();
        return result;
    }

    bool verify() const {
        if (owner.size() % config.slab_pages || committed != owner.size() / config.slab_pages * slab_bytes
            || committed > peak || peak > config.max_vram_bytes || live() > owner.size()
            || owner.size() - live() != free_frames.size()) return false;
        std::vector<bool> ids(records.size()), frames(owner.size());
        for (auto id : free_ids) {
            if (id >= records.size() || ids[id]) return false;
            ids[id] = true;
        }
        for (auto frame : free_frames) {
            if (frame >= owner.size() || frames[frame] || owner[frame] != none) return false;
            frames[frame] = true;
        }
        std::size_t refs = 0;
        for (std::size_t id = 0; id < records.size(); ++id) {
            const auto& r = records[id];
            if (r.refs == 0) {
                if (!ids[id] || r.frame != none) return false;
            } else {
                if (ids[id] || !r.generation || r.frame >= owner.size() || frames[r.frame]
                    || owner[r.frame] != id) return false;
                frames[r.frame] = true;
                refs += r.refs;
            }
        }
        return refs == references && std::all_of(frames.begin(), frames.end(), [](bool f) { return f; });
    }
};

PagePool::PagePool(Config config) : impl_(std::make_unique<Impl>(config)) {}
PagePool::~PagePool() = default;
Page PagePool::allocate() { return impl_->acquire(); }
Page PagePool::clone(Page source) { return impl_->acquire(frame(source)); }

void PagePool::retain(Page page) {
    impl_->checked(page);
    if (impl_->references == none) throw std::overflow_error("reference count");
    ++impl_->records[page.id].refs;
    ++impl_->references;
}

void PagePool::release(Page page) {
    auto& p = *impl_;
    p.checked(page);
    auto& r = p.records[page.id];
    --p.references;
    if (--r.refs == 0) {
        p.free_frames.push_back(r.frame);
        p.free_ids.push_back(page.id);
        p.owner[r.frame] = none;
        r.frame = none;
    }
}

std::size_t PagePool::refcount(Page page) const { return impl_->checked(page).refs; }
std::size_t PagePool::frame(Page page) const { return impl_->checked(page).frame; }
std::size_t PagePool::page_bytes() const { return impl_->page_bytes; }

void PagePool::write(Page page, std::size_t offset, std::span<const Byte> bytes) {
    const auto& r = impl_->checked(page);
    if (r.refs != 1) throw std::logic_error("shared page requires copy-on-write");
    check_range(offset, bytes.size(), page_bytes());
    if (!bytes.empty()) impl_->storage->write(impl_->address(r.frame) + offset, bytes.data(), bytes.size());
}

void PagePool::read(Page page, std::size_t offset, std::span<Byte> out) const {
    const auto pos = impl_->address(frame(page));
    check_range(offset, out.size(), page_bytes());
    if (!out.empty()) impl_->storage->read(pos + offset, out.data(), out.size());
}

Compaction PagePool::compact(Layout layout) { return impl_->compact(layout); }

Stats PagePool::stats() const {
    const auto& p = *impl_;
    return {p.live(), p.references, p.owner.size(), p.slab_bytes, p.committed, p.peak};
}

bool PagePool::verify_invariants() const { return impl_->verify(); }

} // namespace kv_vmm
