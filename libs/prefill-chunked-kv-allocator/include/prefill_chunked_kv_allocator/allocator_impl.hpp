#pragma once

namespace prefill_chunked_kv_allocator {

template <class Token>
std::uint64_t ChunkedKVAllocator::token_at(const SequenceSlot& sequence,
                                           std::size_t old_tokens,
                                           const Token* incoming,
                                           std::size_t position) const noexcept {
    if (position >= old_tokens) {
        return static_cast<std::uint64_t>(incoming[position - old_tokens]);
    }
    const std::size_t page_index = position / page_size_;
    const std::size_t offset = position % page_size_;
    const PageId page = sequence_pages_[static_cast<std::size_t>(&sequence - sequences_.get()) * max_pages_per_sequence_ + page_index];
    return page_tokens_[static_cast<std::size_t>(page) * page_size_ + offset];
}

template <class Token>
std::uint64_t ChunkedKVAllocator::block_hash_for(const SequenceSlot& sequence,
                                                 std::size_t old_tokens,
                                                 const Token* incoming,
                                                 std::size_t block_index,
                                                 std::uint64_t previous_hash) const noexcept {
    std::uint64_t value = previous_hash;
    const std::size_t start = block_index * page_size_;
    for (std::size_t i = 0; i < page_size_; ++i) {
        const std::uint64_t token = token_at(sequence, old_tokens, incoming, start + i);
        value = mix_hash(value ^ mix_hash(token + 0x517cc1b727220a95ULL + static_cast<std::uint64_t>(i)));
    }
    return mix_hash(value ^ static_cast<std::uint64_t>(page_size_));
}

template <class Token>
ChunkedKVAllocator::CommitResult ChunkedKVAllocator::commit_chunk_generic(
    SequenceId sequence_id, const Token* tokens, std::size_t token_count) noexcept {
    CommitResult result;
    result.newly_allocated_pages = std::span<const PageId>(newly_allocated_scratch_.get(), 0);
    if (tokens == nullptr && token_count != 0) {
        result.error = Error::invalid_tokens;
        return result;
    }
    if constexpr (std::is_signed_v<Token>) {
        for (std::size_t i = 0; i < token_count; ++i) {
            if (tokens[i] < 0) {
                result.error = Error::invalid_tokens;
                return result;
            }
        }
    }
    SequenceSlot* sequence = lookup_sequence(sequence_id);
    if (sequence == nullptr) {
        result.error = Error::invalid_sequence;
        return result;
    }
    if (!sequence->reserved) {
        result.error = Error::no_reservation;
        return result;
    }
    if (token_count != sequence->pending_len) {
        result.error = Error::length_mismatch;
        return result;
    }
    const std::size_t old_tokens = sequence->committed_tokens;
    if (token_count > max_context_tokens_ - old_tokens) {
        result.error = Error::context_exceeded;
        return result;
    }
    if (token_count == 0) {
        sequence->reserved = false;
        sequence->pending_len = 0;
        return result;
    }

    const std::size_t new_tokens = old_tokens + token_count;
    const std::size_t old_pages = sequence->page_count;
    const std::size_t new_pages = (new_tokens + page_size_ - 1) / page_size_;
    if (new_pages > max_pages_per_sequence_) {
        result.error = Error::context_exceeded;
        return result;
    }

    const std::size_t first_block = old_tokens / page_size_;
    const std::size_t full_blocks = new_tokens / page_size_;
    std::size_t plan_count = 0;
    std::size_t required_allocations = 0;
    std::uint64_t previous_hash = sequence->rolling_hash;

    for (std::size_t block = first_block; block < full_blocks; ++block) {
        PlanEntry& entry = plan_[plan_count++];
        entry.page_index = block;
        entry.hash = block_hash_for(*sequence, old_tokens, tokens, block, previous_hash);
        entry.existing = (block < old_pages) ? sequence_pages_[static_cast<std::size_t>(sequence - sequences_.get()) * max_pages_per_sequence_ + block] : invalid_page;
        entry.has_existing = entry.existing != invalid_page;
        entry.matched = find_hash_page(entry.hash);
        entry.reuse = entry.matched != invalid_page;
        if (!entry.reuse && !entry.has_existing) {
            ++required_allocations;
        }
        previous_hash = entry.hash;
    }

    const bool has_trailing_partial = (new_tokens % page_size_) != 0;
    const std::size_t trailing_page_index = has_trailing_partial ? new_pages - 1 : 0;
    const bool trailing_page_is_new = has_trailing_partial && trailing_page_index >= old_pages;
    if (trailing_page_is_new) {
        ++required_allocations;
    }

    for (std::size_t i = 0; i < plan_count; ++i) {
        if (plan_[i].reuse) {
            retain_page(plan_[i].matched);
        }
    }
    if (!ensure_free_pages(required_allocations)) {
        for (std::size_t i = 0; i < plan_count; ++i) {
            if (plan_[i].reuse) {
                release_page(plan_[i].matched, true);
            }
        }
        result.error = Error::out_of_pages;
        return result;
    }

    const std::size_t sequence_index = static_cast<std::size_t>(sequence - sequences_.get());
    std::size_t newly_allocated_count = 0;
    std::uint64_t final_hash = sequence->rolling_hash;
    for (std::size_t i = 0; i < plan_count; ++i) {
        PlanEntry& entry = plan_[i];
        PageId selected = invalid_page;
        if (entry.reuse) {
            selected = entry.matched;
            result.reused_tokens += page_size_;
            if (entry.has_existing && entry.existing != selected) {
                free_page(entry.existing);
            }
        } else if (entry.has_existing) {
            selected = entry.existing;
            PageMeta& meta = pages_[selected];
            meta.hash = entry.hash;
            meta.cacheable = true;
            if (!insert_hash_page(entry.hash, selected)) {
                result.error = Error::hash_table_full;
                return result;
            }
            for (std::size_t j = 0; j < page_size_; ++j) {
                page_tokens_[static_cast<std::size_t>(selected) * page_size_ + j] =
                    token_at(*sequence, old_tokens, tokens, entry.page_index * page_size_ + j);
            }
            meta.indexed = true;
        } else {
            selected = allocate_page();
            if (selected == invalid_page) {
                result.error = Error::out_of_pages;
                return result;
            }
            ++newly_allocated_count;
            newly_allocated_scratch_[newly_allocated_count - 1] = selected;
            PageMeta& meta = pages_[selected];
            meta.hash = entry.hash;
            meta.cacheable = true;
            meta.indexed = true;
            for (std::size_t j = 0; j < page_size_; ++j) {
                page_tokens_[static_cast<std::size_t>(selected) * page_size_ + j] =
                    token_at(*sequence, old_tokens, tokens, entry.page_index * page_size_ + j);
            }
            if (!insert_hash_page(entry.hash, selected)) {
                result.error = Error::hash_table_full;
                return result;
            }
        }
        sequence_pages_[sequence_index * max_pages_per_sequence_ + entry.page_index] = selected;
        final_hash = entry.hash;
    }

    if (has_trailing_partial) {
        const std::size_t tail_page = new_pages - 1;
        PageId page = sequence_pages_[sequence_index * max_pages_per_sequence_ + tail_page];
        const bool tail_is_existing = tail_page < old_pages;
        if (!tail_is_existing) {
            page = allocate_page();
            if (page == invalid_page) {
                result.error = Error::out_of_pages;
                return result;
            }
            ++newly_allocated_count;
            newly_allocated_scratch_[newly_allocated_count - 1] = page;
            sequence_pages_[sequence_index * max_pages_per_sequence_ + tail_page] = page;
        }
        const std::size_t offset = tail_is_existing ? old_tokens % page_size_ : 0;
        for (std::size_t j = offset; j < page_size_; ++j) {
            const std::size_t global_position = tail_page * page_size_ + j;
            if (global_position >= new_tokens) break;
            if (global_position < old_tokens) continue;
            page_tokens_[static_cast<std::size_t>(page) * page_size_ + j] =
                static_cast<std::uint64_t>(tokens[global_position - old_tokens]);
        }
    }

    sequence->page_count = new_pages;
    sequence->committed_tokens = new_tokens;
    sequence->rolling_hash = final_hash;
    sequence->reserved = false;
    sequence->pending_len = 0;
    result.newly_allocated_pages = std::span<const PageId>(newly_allocated_scratch_.get(), newly_allocated_count);
    return result;
}

} // namespace prefill_chunked_kv_allocator
