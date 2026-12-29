// SPDX-License-Identifier: MIT
#include "hash_detail.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace paged_kv {
namespace {

constexpr auto empty = std::numeric_limits<std::uint32_t>::max();

std::uint32_t bucket(BlockHash128 hash, std::uint32_t capacity) noexcept {
    const auto mixed = hash.lo ^ std::rotl(hash.hi, 23);
    const auto folded = static_cast<std::uint32_t>(mixed ^ (mixed >> 32));
    // Map the 32-bit value to [0, capacity) without division or rounding capacity.
    return static_cast<std::uint32_t>((std::uint64_t{folded} * capacity) >> 32);
}

} // namespace

// Only the small slot moves during insertion and deletion. Records and token
// copies keep their positions even when a probe cluster wraps around the table.
struct PrefixHashIndex::Slot {
    BlockHash128 hash;
    std::uint32_t distance{};
    std::uint32_t record{empty};
};

struct PrefixHashIndex::Record {
    std::uint64_t parent_id;
    std::uint64_t salt;
    std::uint64_t id;
    PhysicalPageId page; // Next free record when this record is vacant.
    std::uint32_t refs;
};

struct PrefixHashIndex::Probe {
    std::uint32_t pos;
    std::uint32_t distance;
    bool found;
};

PrefixHashIndex::PrefixHashIndex(std::size_t capacity, std::size_t page_tokens,
                                 TokenVerifier verifier, Backend backend)
    : hasher_(backend), verifier_(verifier), capacity_(static_cast<std::uint32_t>(capacity)),
      page_tokens_(page_tokens), free_head_(empty) {
    if (!detail::valid_page_size(page_tokens) || capacity == 0 || capacity > empty) {
        throw std::invalid_argument("invalid capacity or page length");
    }
    slots_ = std::make_unique<Slot[]>(capacity);
    records_ = std::make_unique_for_overwrite<Record[]>(capacity);
    if (!verifier_.matches) {
        if (capacity > std::numeric_limits<std::size_t>::max() / page_tokens) {
            throw std::length_error("token storage too large");
        }
        tokens_ = std::make_unique_for_overwrite<Token[]>(capacity * page_tokens);
    }
}

PrefixHashIndex::~PrefixHashIndex() = default;

BlockKey PrefixHashIndex::make_key(Prefix parent, std::span<const Token> tokens,
                                   std::uint64_t salt) const noexcept {
    if (tokens.size() != page_tokens_) return {};
    return {hasher_.hash(parent.hash, tokens, salt), tokens, parent.id, salt};
}

std::uint32_t PrefixHashIndex::next(std::uint32_t pos) const noexcept {
    return pos + 1 == capacity_ ? 0 : pos + 1;
}

Token* PrefixHashIndex::page_data(std::uint32_t record) const noexcept {
    return tokens_.get() + record * page_tokens_;
}

PrefixHashIndex::Probe PrefixHashIndex::probe(BlockKey key) const noexcept {
    auto pos = bucket(key.hash, capacity_);
    std::uint32_t distance = 0;
    for (; distance < capacity_; ++distance, pos = next(pos)) {
        const auto& slot = slots_[pos];
        // This is also the first slot a new key would steal.
        if (slot.record == empty || slot.distance < distance) break;
        if (slot.hash != key.hash) continue;
        const auto& rec = records_[slot.record];
        if (rec.parent_id != key.parent_id || rec.salt != key.salt) continue;
        const bool match = verifier_.matches
            ? verifier_.matches(verifier_.context, rec.page, key.tokens)
            : std::equal(key.tokens.begin(), key.tokens.end(), page_data(slot.record));
        if (match) return {pos, distance, true};
    }
    return {pos, distance, false};
}

PageRef PrefixHashIndex::entry(const Slot& slot) const noexcept {
    const auto& rec = records_[slot.record];
    return {{slot.hash, rec.id}, rec.page, rec.refs};
}

std::optional<PageRef> PrefixHashIndex::lookup(BlockKey key) const noexcept {
    if (key.tokens.size() != page_tokens_) return std::nullopt;
    const auto result = probe(key);
    if (!result.found) return std::nullopt;
    return entry(slots_[result.pos]);
}

InsertResult PrefixHashIndex::insert(BlockKey key, PhysicalPageId page) noexcept {
    if (key.tokens.size() != page_tokens_) return {InsertStatus::InvalidKey, {}};
    const auto result = probe(key);
    if (result.found) {
        const auto& slot = slots_[result.pos];
        auto& rec = records_[slot.record];
        if (rec.refs == std::numeric_limits<std::uint32_t>::max()) {
            return {InsertStatus::Overflow, {}};
        }
        ++rec.refs;
        return {InsertStatus::Retained, entry(slot)};
    }
    if (size_ == capacity_) return {InsertStatus::Full, {}};
    if (last_id_ == std::numeric_limits<std::uint64_t>::max()) {
        return {InsertStatus::Overflow, {}};
    }

    // Recycle holes before using the next never-occupied record.
    const auto record = free_head_ == empty ? size_ : free_head_;
    if (free_head_ != empty) free_head_ = records_[record].page;
    records_[record] = {key.parent_id, key.salt, ++last_id_, page, 1};
    if (tokens_) std::copy(key.tokens.begin(), key.tokens.end(), page_data(record));

    Slot incoming{key.hash, result.distance, record};
    const auto inserted = entry(incoming);
    auto pos = result.pos;
    while (slots_[pos].record != empty) {
        if (slots_[pos].distance < incoming.distance) std::swap(incoming, slots_[pos]);
        ++incoming.distance;
        pos = next(pos);
    }
    slots_[pos] = incoming;
    ++size_;
    return {InsertStatus::Inserted, inserted};
}

bool PrefixHashIndex::release(BlockKey key) noexcept {
    if (key.tokens.size() != page_tokens_) return false;
    const auto result = probe(key);
    if (!result.found) return false;

    const auto record = slots_[result.pos].record;
    auto& rec = records_[record];
    if (--rec.refs != 0) return true;
    rec.page = free_head_;
    free_head_ = record;
    --size_;

    auto hole = result.pos;
    auto from = next(hole);
    while (from != result.pos && slots_[from].record != empty && slots_[from].distance > 0) {
        slots_[hole] = slots_[from];
        --slots_[hole].distance;
        hole = from;
        from = next(from);
    }
    slots_[hole] = {};
    return true;
}

std::size_t PrefixHashIndex::match_longest_prefix(std::span<const Token> tokens,
                                                   std::span<PhysicalPageId> out_pages,
                                                   std::uint64_t salt) const noexcept {
    Prefix parent{};
    std::size_t count = 0;
    while (tokens.size() >= page_tokens_ && count < out_pages.size()) {
        const auto hit = lookup(make_key(parent, tokens.first(page_tokens_), salt));
        if (!hit) break;
        out_pages[count++] = hit->page;
        parent = hit->prefix;
        tokens = tokens.subspan(page_tokens_);
    }
    return count;
}

} // namespace paged_kv
