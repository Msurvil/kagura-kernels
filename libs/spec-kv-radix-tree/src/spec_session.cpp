#include "spec_kv/spec_session.hpp"

#include <algorithm>
#include <stdexcept>

namespace spec_kv {

SpecSession::SpecSession(PagePool& pool, PrefixRadixTree& tree, std::size_t max_tokens)
    : pool_(pool), tree_(tree), max_tokens_(max_tokens),
      max_pages_(max_tokens == 0U ? 0U : 1U + (max_tokens - 1U) / pool.page_size()) {
    if (max_tokens_ == 0U || max_tokens_ == kFailure || &pool != &tree.pool_) {
        throw std::invalid_argument("Invalid token capacity or mismatched session pool");
    }
    tokens_ = std::make_unique<std::uint32_t[]>(max_tokens_);
    pages_ = std::make_unique<PageId[]>(max_pages_);
    page_lengths_ = std::make_unique<std::size_t[]>(max_pages_);
    next_ = tree_.sessions_;
    tree_.sessions_ = this;
}

SpecSession::~SpecSession() {
    clear();
    auto** link = &tree_.sessions_;
    while (*link != this) {
        link = &(*link)->next_;
    }
    *link = next_;
}

void SpecSession::finish_draft(bool restore) noexcept {
    if (saved_tail_ != kInvalidPage) {
        if (restore) {
            const auto tail = draft_base_ / pool_.page_size();
            pool_.release_active(pages_[tail]);
            pages_[tail] = saved_tail_;
        } else {
            pool_.release_active(saved_tail_);
        }
        saved_tail_ = kInvalidPage;
    }
    draft_base_ = 0U;
    draft_count_ = 0U;
}

void SpecSession::clear() noexcept {
    finish_draft(false);
    for (std::size_t i = 0U; i < page_count_; ++i) {
        pool_.release_active(pages_[i]);
    }
    page_count_ = 0U;
    token_count_ = 0U;
    active_ = false;
}

bool SpecSession::fork_from(const SpecSession& source) noexcept {
    if (active_ || !source.active_ || source.draft_count_ != 0U ||
        &tree_ != &source.tree_ || source.token_count_ > max_tokens_) {
        return false;
    }
    for (std::size_t i = 0U; i < source.page_count_; ++i) {
        if (!pool_.retain_active(source.pages_[i])) {
            clear();
            return false;
        }
        pages_[i] = source.pages_[i];
        page_lengths_[i] = source.page_lengths_[i];
        ++page_count_;
    }
    token_count_ = source.token_count_;
    std::copy_n(source.tokens_.get(), token_count_, tokens_.get());
    active_ = true;
    return true;
}

bool SpecSession::collapse(std::span<SpecSession* const> branches, std::size_t winner) noexcept {
    if (winner >= branches.size() || branches[winner] == nullptr ||
        branches[winner]->draft_count_ != 0U) {
        return false;
    }
    for (std::size_t i = 0U; i < branches.size(); ++i) {
        auto* branch = branches[i];
        if (branch == nullptr || !branch->active_ || &branch->tree_ != &branches[winner]->tree_) {
            return false;
        }
        for (std::size_t j = 0U; j < i; ++j) {
            if (branch == branches[j]) {
                return false;
            }
        }
    }
    for (std::size_t i = 0U; i < branches.size(); ++i) {
        if (i != winner) {
            branches[i]->clear();
        }
    }
    return true;
}

std::size_t SpecSession::attach_prefix(std::span<const std::uint32_t> requested) noexcept {
    if (requested.size() > max_tokens_ &&
        tree_.nodes_[tree_.longest(requested.first(max_tokens_ + 1U))].depth > max_tokens_) {
        return kFailure;
    }
    clear();
    const auto match = tree_.collect_match_pages(requested, pages_.get(), page_lengths_.get(), max_pages_);
    for (std::size_t i = 0U; i < match.page_count; ++i) {
        if (!pool_.retain_active(pages_[i])) {
            clear();
            return kFailure;
        }
        ++page_count_;
    }
    token_count_ = match.matched_tokens;
    for (std::size_t i = 0U; i < token_count_; ++i) {
        tokens_[i] = requested[i];
    }
    active_ = true;
    return token_count_;
}

std::size_t SpecSession::pages_needed_for_append(std::size_t count) const noexcept {
    if (count == 0U) {
        return 0U;
    }
    const auto size = pool_.page_size();
    const auto used = token_count_ % size;
    const auto extra = 1U + (token_count_ + count - 1U) / size - page_count_;
    const bool copy_tail = used != 0U && !pool_.can_write_exclusive(pages_[page_count_ - 1U]);
    return extra + (copy_tail ? 1U : 0U);
}

bool SpecSession::ensure_writable_tail() noexcept {
    if (token_count_ == 0U || token_count_ % pool_.page_size() == 0U) {
        return true;
    }
    const std::size_t tail_index = page_count_ - 1U;
    const PageId old_page = pages_[tail_index];
    if (pool_.can_write_exclusive(old_page)) {
        return true;
    }
    const PageId replacement = pool_.allocate_active();
    if (replacement == kInvalidPage) {
        return false;
    }
    if (!pool_.copy_tokens(replacement, old_page, page_lengths_[tail_index])) {
        pool_.release_active(replacement);
        return false;
    }
    pages_[tail_index] = replacement;
    if (draft_count_ != 0U && token_count_ == draft_base_) {
        // Transfer the old reference to the draft until acceptance is known.
        saved_tail_ = old_page;
    } else {
        pool_.release_active(old_page);
    }
    return true;
}

bool SpecSession::append_one(std::uint32_t token) noexcept {
    if (token_count_ >= max_tokens_) {
        return false;
    }
    const std::size_t page_size = pool_.page_size();
    if (page_count_ == 0U || page_lengths_[page_count_ - 1U] == page_size) {
        const PageId page = pool_.allocate_active();
        if (page == kInvalidPage || page_count_ >= max_pages_) {
            if (page != kInvalidPage) {
                pool_.release_active(page);
            }
            return false;
        }
        pages_[page_count_] = page;
        page_lengths_[page_count_] = 0U;
        ++page_count_;
    } else if (!ensure_writable_tail()) {
        return false;
    }
    const std::size_t tail = page_count_ - 1U;
    if (!pool_.write_token(pages_[tail], page_lengths_[tail], token)) {
        return false;
    }
    tokens_[token_count_] = token;
    ++page_lengths_[tail];
    ++token_count_;
    return true;
}

bool SpecSession::append_confirmed(std::span<const std::uint32_t> tokens) noexcept {
    if (draft_count_ != 0U || tokens.size() > max_tokens_ - token_count_ ||
        pages_needed_for_append(tokens.size()) > pool_.free_pages()) {
        return false;
    }
    active_ = true;
    for (const std::uint32_t token : tokens) {
        if (!append_one(token)) {
            return false;
        }
    }
    return true;
}

bool SpecSession::begin_spec_step(std::span<const std::uint32_t> draft_tokens) noexcept {
    if (!active_ || draft_count_ != 0U || draft_tokens.empty() || draft_tokens.size() > 8U ||
        draft_tokens.size() > max_tokens_ - token_count_ ||
        pages_needed_for_append(draft_tokens.size()) > pool_.free_pages()) {
        return false;
    }
    draft_base_ = token_count_;
    draft_count_ = draft_tokens.size();
    for (const std::uint32_t token : draft_tokens) {
        if (!append_one(token)) {
            rollback_to(draft_base_);
            return false;
        }
    }
    return true;
}

bool SpecSession::truncate(std::size_t target) noexcept {
    if (target > token_count_) {
        return false;
    }
    const std::size_t page_size = pool_.page_size();
    const std::size_t wanted_pages = target == 0U ? 0U : 1U + (target - 1U) / page_size;
    while (page_count_ > wanted_pages) {
        --page_count_;
        pool_.release_active(pages_[page_count_]);
        pages_[page_count_] = kInvalidPage;
        page_lengths_[page_count_] = 0U;
    }
    if (wanted_pages != 0U) {
        page_lengths_[wanted_pages - 1U] = target - (wanted_pages - 1U) * page_size;
    }
    token_count_ = target;
    return true;
}

bool SpecSession::commit_spec_step(std::size_t accepted_count,
                                   std::optional<std::uint32_t> bonus_token) noexcept {
    if (!active_ || draft_count_ == 0U || accepted_count > draft_count_) {
        return false;
    }
    const auto target = draft_base_ + accepted_count;
    if (bonus_token) {
        if (target == max_tokens_) {
            return false;
        }
        // Check capacity at the accepted boundary. A discarded draft page may
        // supply the bonus even when the pool currently has no free frames.
        const auto size = pool_.page_size();
        const auto keep = target == 0U ? 0U : 1U + (target - 1U) / size;
        bool space = pool_.free_pages() != 0U || pool_.can_write_exclusive(saved_tail_) ||
                     (target % size != 0U && pool_.can_write_exclusive(pages_[keep - 1U]));
        for (auto i = keep; !space && i < page_count_; ++i) {
            space = pool_.can_write_exclusive(pages_[i]);
        }
        if (!space) {
            return false;
        }
    }
    finish_draft(accepted_count == 0U && !bonus_token);
    truncate(target);
    return !bonus_token || append_one(*bonus_token);
}

bool SpecSession::rollback_to(std::size_t token_count) noexcept {
    if (!active_ || token_count > token_count_) {
        return false;
    }
    if (draft_count_ != 0U) {
        if (token_count <= draft_base_) {
            finish_draft(true);
        } else {
            draft_count_ = token_count - draft_base_;
        }
    }
    return truncate(token_count);
}

bool SpecSession::park_to_tree() noexcept {
    if (!active_ || draft_count_ != 0U) {
        return false;
    }
    if (!tree_.insert_from_pages(std::span<const std::uint32_t>(tokens_.get(), token_count_),
                                 std::span<const PageId>(pages_.get(), page_count_),
                                 std::span<const std::size_t>(page_lengths_.get(), page_count_))) {
        return false;
    }
    clear();
    return true;
}

std::span<const std::uint32_t> SpecSession::logical_tokens() const noexcept {
    return std::span<const std::uint32_t>(tokens_.get(), token_count_);
}

PageId SpecSession::physical_page_at(std::size_t index) const noexcept {
    return index < page_count_ ? pages_[index] : kInvalidPage;
}

std::size_t SpecSession::page_tokens_at(std::size_t index) const noexcept {
    return index < page_count_ ? page_lengths_[index] : 0U;
}

SessionAudit SpecSession::audit_invariants() const noexcept {
    SessionAudit audit{};
    audit.token_count = token_count_;
    audit.page_count = page_count_;
    const auto size = pool_.page_size();
    if (token_count_ > max_tokens_ || page_count_ > max_pages_ ||
        page_count_ != (token_count_ == 0U ? 0U : 1U + (token_count_ - 1U) / size) ||
        (!active_ && token_count_ != 0U) || draft_count_ > token_count_ ||
        draft_base_ != (draft_count_ == 0U ? 0U : token_count_ - draft_count_)) {
        return audit;
    }
    if (saved_tail_ != kInvalidPage) {
        const auto length = draft_base_ % size;
        if (draft_count_ == 0U || length == 0U || pool_.active_ref_count(saved_tail_) == 0U ||
            saved_tail_ == pages_[draft_base_ / size]) {
            return audit;
        }
        for (std::size_t i = 0U; i < length; ++i) {
            if (pool_.read_token(saved_tail_, i) != tokens_[draft_base_ - length + i]) {
                return audit;
            }
        }
    }
    for (std::size_t i = 0U; i < page_count_; ++i) {
        const auto expected = std::min(size, token_count_ - i * size);
        if (pool_.active_ref_count(pages_[i]) == 0U || page_lengths_[i] != expected) {
            return audit;
        }
        for (std::size_t j = 0U; j < expected; ++j) {
            if (pool_.read_token(pages_[i], j) != tokens_[i * size + j]) {
                return audit;
            }
        }
    }
    audit.ok = true;
    return audit;
}

}  // namespace spec_kv
