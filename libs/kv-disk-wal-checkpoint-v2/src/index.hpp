#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace kvwal::detail {

using Id = std::uint32_t;
using Key = std::uint64_t;
inline constexpr Id none = std::numeric_limits<Id>::max();

struct Page {
    Key hash = 0;
    Id refs = 0;
    Id chain = none;
    Id older = none;
    Id newer = none;
    bool marked = false;
};

struct Session {
    Key key = 0;
    Id count = 0;
    Id first = none;
    Id next = none;
};

struct Link {
    Id page;
    Id next;
};

// All lists use indices into fixed-size pools. Every nonempty session owns at
// least one link, so the link budget also bounds the number of session nodes.
class Index {
    std::vector<Key> free_bits_;
    Id first_word_ = 0;
    std::vector<Id> hashes_;
    std::vector<Id> buckets_;
    Id free_session_ = none;
    Id free_link_ = none;
    Id newest_ = none;

    Id bucket(Key key) const noexcept {
        key ^= key >> 32;
        key *= 0xc419ba579e713fa5ULL;
        return static_cast<Id>((key ^ (key >> 32)) % buckets_.size());
    }

    void release(Id slot) noexcept {
        auto& p = pages[slot];
        p.older = newest_;
        p.newer = none;
        if (newest_ != none) pages[newest_].newer = slot;
        else oldest = slot;
        newest_ = slot;
        ++idle;
    }

    void take(Id slot) noexcept {
        auto& p = pages[slot];
        if (p.older != none) pages[p.older].newer = p.newer;
        else oldest = p.newer;
        if (p.newer != none) pages[p.newer].older = p.older;
        else newest_ = p.older;
        p.older = p.newer = none;
        --idle;
    }

    void remove_session(Id& pos) noexcept {
        const auto id = pos;
        auto& s = sessions[id];
        for (Id i = s.first; i != none;) {
            auto& link = links[i];
            if (--pages[link.page].refs == 0) release(link.page);
            const auto next = link.next;
            link.next = free_link_;
            free_link_ = i;
            i = next;
        }
        pos = s.next;
        link_count -= s.count;
        --session_count;
        s = Session{};
        s.next = free_session_;
        free_session_ = id;
    }

public:
    std::vector<Page> pages;
    std::vector<Session> sessions;
    std::vector<Link> links;
    Id oldest = none;
    Id resident = 0, idle = 0, link_count = 0, session_count = 0;

    Index(Id capacity, Id max_links)
        : free_bits_((Key{capacity} + 63) / 64), hashes_(capacity), buckets_(max_links),
          pages(capacity), sessions(max_links), links(max_links) {}

    void reset() noexcept {
        std::fill(free_bits_.begin(), free_bits_.end(), ~Key{0});
        std::fill(hashes_.begin(), hashes_.end(), none);
        std::fill(buckets_.begin(), buckets_.end(), none);
        std::fill(pages.begin(), pages.end(), Page{});
        oldest = newest_ = free_session_ = free_link_ = none;
        resident = idle = session_count = link_count = first_word_ = 0;
        for (auto i = static_cast<Id>(links.size()); i > 0; --i) {
            sessions[i - 1] = {0, 0, none, free_session_};
            links[i - 1] = {none, free_link_};
            free_session_ = free_link_ = i - 1;
        }
    }

    [[nodiscard]] bool vacant(Id slot) const noexcept {
        return (free_bits_[slot / 64] & (Key{1} << (slot % 64))) != 0;
    }

    [[nodiscard]] Id next_free(Id from) const noexcept {
        auto w = std::max(first_word_, from / 64);
        if (w >= free_bits_.size()) return none;
        Key bits = free_bits_[w];
        if (w == from / 64) bits &= ~Key{0} << (from % 64);
        while (!bits && ++w < free_bits_.size()) bits = free_bits_[w];
        if (!bits) return none;
        const auto slot = 64 * w + static_cast<Id>(std::countr_zero(bits));
        return slot < pages.size() ? slot : none;
    }

    [[nodiscard]] Id lookup(Key hash) const noexcept { return hashes_[hash % pages.size()]; }

    void insert(Id slot, Key hash) noexcept {
        auto& head = hashes_[hash % pages.size()];
        pages[slot] = {hash, 0, head};
        head = slot;
        free_bits_[slot / 64] &= ~(Key{1} << (slot % 64));
        while (first_word_ < free_bits_.size() && !free_bits_[first_word_]) ++first_word_;
        release(slot);
        ++resident;
    }

    void evict(Id slot) noexcept {
        take(slot);
        auto* pos = &hashes_[pages[slot].hash % pages.size()];
        while (*pos != slot) pos = &pages[*pos].chain;
        *pos = pages[slot].chain;
        free_bits_[slot / 64] |= Key{1} << (slot % 64);
        first_word_ = std::min(first_word_, slot / 64);
        pages[slot] = {};
        --resident;
    }

    [[nodiscard]] const Session* find(Key key) const noexcept {
        for (Id i = buckets_[bucket(key)]; i != none; i = sessions[i].next)
            if (sessions[i].key == key) return &sessions[i];
        return nullptr;
    }

    [[nodiscard]] Id count(Key key) const noexcept {
        const auto* session = find(key);
        return session ? session->count : 0;
    }

    [[nodiscard]] Id at(Key key, Id ordinal) const noexcept {
        const auto* session = find(key);
        if (!session || ordinal >= session->count) return none;
        Id i = session->first;
        for (; ordinal; --ordinal) i = links[i].next;
        return links[i].page;
    }

    void replace(Key key, std::span<const Id> slots) noexcept {
        auto& head = buckets_[bucket(key)];
        auto* pos = &head;
        while (*pos != none && sessions[*pos].key != key) pos = &sessions[*pos].next;
        if (*pos != none) remove_session(*pos);
        if (slots.empty()) return;
        auto& s = sessions[free_session_];
        const auto id = free_session_;
        free_session_ = s.next;
        s = {key, static_cast<Id>(slots.size()), none, head};
        head = id;
        auto* next = &s.first;
        for (Id slot : slots) {
            if (pages[slot].refs++ == 0) take(slot);
            const auto i = free_link_;
            free_link_ = links[i].next;
            links[i] = {slot, none};
            *next = i;
            next = &links[i].next;
        }
        ++session_count;
        link_count += s.count;
    }

    void discard_marked() noexcept {
        for (auto& s : sessions) {
            for (Id i = s.first; i != none; i = links[i].next) {
                if (pages[links[i].page].marked) {
                    replace(s.key, {});
                    break;
                }
            }
        }
        for (Id i = 0; i < pages.size(); ++i)
            if (pages[i].marked) evict(i);
    }
};

} // namespace kvwal::detail
