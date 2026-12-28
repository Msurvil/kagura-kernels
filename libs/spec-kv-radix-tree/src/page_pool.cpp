#include "spec_kv/page_pool.hpp"

#include <algorithm>
#include <stdexcept>

namespace spec_kv {

PagePool::PagePool(std::size_t page_count, std::size_t page_size)
    : page_count_(page_count), page_size_(page_size) {
    if (page_count == 0U || page_count > static_cast<std::size_t>(kInvalidPage) ||
        page_size == 0U || page_size > kMaxPageTokens) {
        throw std::invalid_argument("PagePool dimensions are outside supported bounds");
    }
    frames_ = std::make_unique<PageFrame[]>(page_count_);
    free_stack_ = std::make_unique<PageId[]>(page_count_);
    audit_seen_ = std::make_unique<bool[]>(page_count_);
    free_top_ = page_count_;
    for (std::size_t index = 0U; index < page_count_; ++index) {
        const PageId id = static_cast<PageId>(page_count_ - index - 1U);
        free_stack_[index] = id;
    }
}

PagePool::~PagePool() = default;

bool PagePool::valid(PageId page) const noexcept {
    return page != kInvalidPage && static_cast<std::size_t>(page) < page_count_ &&
           frames_[page].allocated;
}

void PagePool::initialize_frame(PageId page) noexcept {
    frames_[page] = PageFrame{};
    frames_[page].allocated = true;
}

bool PagePool::eligible(const PageFrame& frame) noexcept {
    return frame.allocated && frame.role != Role::internal && frame.active_refs == 0U &&
           frame.tree_refs == 1U && frame.pins == 0U;
}

bool PagePool::writable(PageId page) const noexcept {
    return valid(page) && frames_[page].role == Role::standalone &&
           frames_[page].pins == 0U && ref_count(page) == 1U;
}

void PagePool::mark_cached(PageId page, bool internal) noexcept {
    frames_[page].role = internal ? Role::internal : Role::leaf;
    if (internal) {
        lru_remove(page);
    } else {
        lru_add(page);
    }
}

PageId PagePool::allocate_active() noexcept {
    if (free_top_ == 0U) {
        return kInvalidPage;
    }
    const PageId page = free_stack_[free_top_ - 1U];
    --free_top_;
    initialize_frame(page);
    frames_[page].active_refs = 1U;
    return page;
}

PageId PagePool::allocate_tree() noexcept {
    const PageId page = allocate_active();
    if (page == kInvalidPage) {
        return page;
    }
    frames_[page].active_refs = 0U;
    frames_[page].tree_refs = 1U;
    lru_add(page);
    return page;
}

void PagePool::lru_remove(PageId page) noexcept {
    if (!valid(page)) {
        return;
    }
    PageFrame& frame = frames_[page];
    const bool linked = lru_head_ == page || lru_tail_ == page ||
                        frame.lru_prev != kInvalidPage || frame.lru_next != kInvalidPage;
    if (!linked) {
        return;
    }
    if (frame.lru_prev == kInvalidPage) {
        lru_head_ = frame.lru_next;
    } else {
        frames_[frame.lru_prev].lru_next = frame.lru_next;
    }
    if (frame.lru_next == kInvalidPage) {
        lru_tail_ = frame.lru_prev;
    } else {
        frames_[frame.lru_next].lru_prev = frame.lru_prev;
    }
    frame.lru_prev = kInvalidPage;
    frame.lru_next = kInvalidPage;
}

void PagePool::lru_add(PageId page) noexcept {
    if (!valid(page)) {
        return;
    }
    PageFrame& frame = frames_[page];
    if (!eligible(frame) ||
        lru_head_ == page || lru_tail_ == page || frame.lru_prev != kInvalidPage ||
        frame.lru_next != kInvalidPage) {
        return;
    }
    frame.lru_prev = lru_tail_;
    frame.lru_next = kInvalidPage;
    if (lru_tail_ == kInvalidPage) {
        lru_head_ = page;
    } else {
        frames_[lru_tail_].lru_next = page;
    }
    lru_tail_ = page;
}

void PagePool::reclaim_if_unowned(PageId page) noexcept {
    if (!valid(page)) {
        return;
    }
    PageFrame& frame = frames_[page];
    if (frame.active_refs == 0U && frame.tree_refs == 0U && frame.pins == 0U) {
        lru_remove(page);
        frame.allocated = false;
        frame.lru_prev = kInvalidPage;
        frame.lru_next = kInvalidPage;
        free_stack_[free_top_] = page;
        ++free_top_;
    }
}

bool PagePool::retain_active(PageId page) noexcept {
    if (!valid(page) || ref_count(page) == std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    lru_remove(page);
    ++frames_[page].active_refs;
    return true;
}

bool PagePool::release_active(PageId page) noexcept {
    if (!valid(page) || frames_[page].active_refs == 0U) {
        return false;
    }
    --frames_[page].active_refs;
    if (frames_[page].active_refs == 0U && frames_[page].tree_refs != 0U && frames_[page].pins == 0U) {
        lru_add(page);
    }
    reclaim_if_unowned(page);
    return true;
}

bool PagePool::retain_tree(PageId page) noexcept {
    if (!valid(page) || ref_count(page) == std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    lru_remove(page);
    ++frames_[page].tree_refs;
    lru_add(page);
    return true;
}

bool PagePool::release_tree(PageId page) noexcept {
    if (!valid(page) || frames_[page].tree_refs == 0U) {
        return false;
    }
    --frames_[page].tree_refs;
    if (frames_[page].tree_refs == 0U) {
        frames_[page].role = Role::standalone;
        lru_remove(page);
    }
    if (frames_[page].active_refs == 0U && frames_[page].tree_refs != 0U && frames_[page].pins == 0U) {
        lru_add(page);
    }
    reclaim_if_unowned(page);
    return true;
}

bool PagePool::pin(PageId page) noexcept {
    if (!valid(page) || frames_[page].pins == std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    lru_remove(page);
    ++frames_[page].pins;
    return true;
}

bool PagePool::unpin(PageId page) noexcept {
    if (!valid(page) || frames_[page].pins == 0U) {
        return false;
    }
    --frames_[page].pins;
    if (frames_[page].pins == 0U && frames_[page].active_refs == 0U &&
        frames_[page].tree_refs != 0U) {
        lru_add(page);
    }
    reclaim_if_unowned(page);
    return true;
}

void PagePool::touch(PageId page) noexcept {
    if (valid(page) && lru_tail_ != page && eligible(frames_[page])) {
        lru_remove(page);
        lru_add(page);
    }
}

bool PagePool::write_token(PageId page, std::size_t offset, std::uint32_t token) noexcept {
    if (offset >= page_size_ || !writable(page)) {
        return false;
    }
    frames_[page].tokens[offset] = token;
    return true;
}

std::uint32_t PagePool::read_token(PageId page, std::size_t offset) const noexcept {
    if (!valid(page) || offset >= page_size_) {
        return 0U;
    }
    return frames_[page].tokens[offset];
}

bool PagePool::copy_tokens(PageId destination, PageId source, std::size_t count) noexcept {
    if (count > page_size_ || !valid(source) || !writable(destination)) {
        return false;
    }
    for (std::size_t index = 0U; index < count; ++index) {
        frames_[destination].tokens[index] = frames_[source].tokens[index];
    }
    return true;
}

std::uint32_t PagePool::active_ref_count(PageId page) const noexcept {
    return valid(page) ? frames_[page].active_refs : 0U;
}

std::uint32_t PagePool::tree_ref_count(PageId page) const noexcept {
    return valid(page) ? frames_[page].tree_refs : 0U;
}

std::uint32_t PagePool::ref_count(PageId page) const noexcept {
    return valid(page) ? frames_[page].active_refs + frames_[page].tree_refs : 0U;
}

std::uint32_t PagePool::pin_count(PageId page) const noexcept {
    return valid(page) ? frames_[page].pins : 0U;
}

bool PagePool::can_write_exclusive(PageId page) const noexcept {
    return valid(page) && frames_[page].active_refs == 1U && frames_[page].tree_refs == 0U &&
           frames_[page].pins == 0U;
}

bool PagePool::is_allocated(PageId page) const noexcept {
    return valid(page);
}

std::size_t PagePool::pinned_pages() const noexcept {
    std::size_t count = 0U;
    for (std::size_t index = 0U; index < page_count_; ++index) {
        if (frames_[index].pins != 0U || frames_[index].active_refs != 0U) {
            ++count;
        }
    }
    return count;
}

std::size_t PagePool::evictable_pages() const noexcept {
    std::size_t count = 0U;
    for (std::size_t index = 0U; index < page_count_; ++index) {
        const PageFrame& frame = frames_[index];
        if (eligible(frame)) {
            ++count;
        }
    }
    return count;
}

void PagePool::set_eviction_callback(EvictionCallback callback, void* context) noexcept {
    eviction_callback_ = callback;
    eviction_context_ = context;
}

bool PagePool::evict_one() noexcept {
    const PageId candidate = lru_head_;
    if (candidate == kInvalidPage || eviction_callback_ == nullptr) {
        return false;
    }
    // The callback releases the tree reference, unlinking the victim.
    return eviction_callback_(candidate, eviction_context_) && !valid(candidate);
}

std::size_t PagePool::evict_cold(std::size_t limit) noexcept {
    std::size_t evicted = 0U;
    while (evicted < limit && evict_one()) {
        ++evicted;
    }
    return evicted;
}

PoolAudit PagePool::audit_invariants() const noexcept {
    PoolAudit audit{};
    audit.total_pages = page_count_;
    audit.free_pages = free_top_;
    if (free_top_ > page_count_) {
        return audit;
    }
    std::fill_n(audit_seen_.get(), page_count_, false);
    for (std::size_t i = 0U; i < free_top_; ++i) {
        const PageId id = free_stack_[i];
        if (id >= page_count_ || frames_[id].allocated || audit_seen_[id]) {
            return audit;
        }
        audit_seen_[id] = true;
    }

    PageId previous = kInvalidPage;
    for (PageId id = lru_head_; id != kInvalidPage; id = frames_[id].lru_next) {
        if (!valid(id) || audit_seen_[id] || frames_[id].lru_prev != previous ||
            !eligible(frames_[id])) {
            return audit;
        }
        audit_seen_[id] = true;
        previous = id;
        ++audit.lru_pages;
    }
    if (previous != lru_tail_) {
        return audit;
    }
    for (std::size_t i = 0U; i < page_count_; ++i) {
        const PageFrame& frame = frames_[i];
        if (audit_seen_[i] != (!frame.allocated || eligible(frame)) ||
            (!eligible(frame) && (frame.lru_prev != kInvalidPage || frame.lru_next != kInvalidPage)) ||
            (frame.role != Role::standalone && frame.tree_refs == 0U)) {
            return audit;
        }
        const bool owned = frame.active_refs != 0U || frame.tree_refs != 0U || frame.pins != 0U;
        if (owned != frame.allocated ||
            frame.active_refs > std::numeric_limits<std::uint32_t>::max() - frame.tree_refs) {
            return audit;
        }
        if (frame.allocated) {
            ++audit.allocated_pages;
            if (frame.tree_refs != 0U) {
                ++audit.in_tree_pages;
            } else if (frame.active_refs != 0U) {
                ++audit.active_unshared_pages;
            } else {
                ++audit.pinned_only_pages;
            }
        }
    }
    audit.ok = audit.allocated_pages == page_count_ - free_top_;
    return audit;
}

bool PagePool::verify_invariants() const noexcept {
    return audit_invariants().ok;
}

}  // namespace spec_kv
