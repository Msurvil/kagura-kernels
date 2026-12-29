// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace swa {

using Position = std::uint64_t;

struct Config {
    std::size_t sink_tokens;
    std::size_t window_size;
    std::size_t page_size;
    std::size_t max_draft = 1;
};

struct Interval {
    Position begin;
    Position end;  // Exclusive

    [[nodiscard]] constexpr Position size() const noexcept { return end - begin; }
    [[nodiscard]] constexpr bool contains(Position pos) const noexcept {
        return begin <= pos && pos < end;
    }
    bool operator==(const Interval&) const = default;
};

struct VisibleRange {
    Interval sink;
    Interval window;

    [[nodiscard]] constexpr bool contains(Position pos) const noexcept {
        return sink.contains(pos) || window.contains(pos);
    }
    bool operator==(const VisibleRange&) const = default;
};

struct Location {
    std::size_t physical_page;
    std::size_t slot_offset;
    bool operator==(const Location&) const = default;
};

struct Span {
    Position logical_begin;
    std::size_t physical_page;
    std::size_t slot_offset;
    std::size_t count;
    bool operator==(const Span&) const = default;
};

// One sequence. KV is the entire per-token record, including both key and value.
// Paged views use separate sink and window page tables over one compact array.
template<class KV>
class Ring {
    static_assert(std::is_trivially_copyable_v<KV> && std::is_default_constructible_v<KV>,
                  "KV must be trivially copyable and default constructible");
    static_assert(!std::is_same_v<KV, bool>, "Use a byte instead of a packed vector<bool>");

    static constexpr Position unused = (std::numeric_limits<Position>::max)();

    struct Undo {
        Position previous;
        std::array<std::byte, sizeof(KV)> bytes;
    };

    static std::size_t pages(std::size_t size, std::size_t page_size) noexcept {
        return size / page_size + (size % page_size != 0);
    }

    static bool valid_geometry(Config c) noexcept {
        return c.page_size > 0 && c.max_draft > 0 && c.max_draft <= c.window_size &&
               c.sink_tokens <= (std::numeric_limits<std::size_t>::max)() - c.window_size;
    }

    static Config validate(Config c) {
        if (!valid_geometry(c)) {
            throw std::invalid_argument("invalid SWA page size, draft limit or capacity");
        }
        const auto capacity = c.sink_tokens + c.window_size;
        if (capacity > std::vector<KV>().max_size() ||
            capacity > std::vector<Position>().max_size() ||
            c.max_draft > std::vector<Undo>().max_size()) {
            throw std::invalid_argument("storage exceeds container limits");
        }
        return c;
    }

public:
    explicit Ring(Config config)
        : config_(validate(config)),
          sink_pages_(pages(config_.sink_tokens, config_.page_size)),
          page_count_(sink_pages_ + pages(config_.window_size, config_.page_size)),
          data_(config_.sink_tokens + config_.window_size),
          tags_(data_.size(), unused),
          undo_(config_.max_draft) {}

    [[nodiscard]] Config config() const noexcept { return config_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return data_.size(); }
    [[nodiscard]] std::size_t page_count() const noexcept { return page_count_; }
    [[nodiscard]] Position total_tokens() const noexcept { return total_; }
    [[nodiscard]] bool in_spec() const noexcept { return spec_begin_.has_value(); }
    [[nodiscard]] Position committed_tokens() const noexcept {
        return spec_begin_.value_or(total_);
    }
    [[nodiscard]] std::size_t draft_size() const noexcept {
        return static_cast<std::size_t>(total_ - committed_tokens());
    }

    // Geometry only. Historical payloads may already have been evicted.
    [[nodiscard]] VisibleRange visible_range(Position total_tokens) const noexcept {
        const auto prefix = (std::min<Position>)(config_.sink_tokens, total_tokens);
        const auto tail = (std::min<Position>)(config_.window_size, total_tokens - prefix);
        return {{0, prefix}, {total_tokens - tail, total_tokens}};
    }

    [[nodiscard]] VisibleRange visible_range() const noexcept { return visible_range(total_); }

    [[nodiscard]] Location locate(Position pos) const {
        return location(checked_slot(pos));
    }

    [[nodiscard]] const KV& at(Position pos) const { return data_[checked_slot(pos)]; }

    // Both regions can have a short last page. No page straddles the boundary.
    [[nodiscard]] std::span<const KV> page(std::size_t id) const {
        if (id >= page_count_) {
            throw std::out_of_range("invalid physical page");
        }
        const bool sink = id < sink_pages_;
        const auto base = sink ? 0 : config_.sink_tokens;
        const auto index = sink ? id : id - sink_pages_;
        const auto start = base + index * config_.page_size;
        const auto limit = sink ? config_.sink_tokens : capacity();
        return {data_.data() + start, (std::min)(config_.page_size, limit - start)};
    }

    // Allocation-free, chronological runs. Mutating the ring invalidates iteration.
    class SpanIterator {
    public:
        using value_type = Span;
        using difference_type = std::ptrdiff_t;
        using iterator_concept = std::forward_iterator_tag;
        using iterator_category = std::input_iterator_tag;
        using reference = Span;
        using pointer = void;

        SpanIterator() = default;
        [[nodiscard]] Span operator*() const noexcept { return ring_->run(pos_); }
        SpanIterator& operator++() noexcept {
            pos_ += (**this).count;
            if (pos_ == ring_->config_.sink_tokens) {
                pos_ = ring_->visible_range().window.begin;
            }
            return *this;
        }
        SpanIterator operator++(int) noexcept {
            auto old = *this;
            ++*this;
            return old;
        }
        bool operator==(const SpanIterator&) const = default;

    private:
        friend class Ring;
        SpanIterator(const Ring* ring, Position pos) noexcept : ring_(ring), pos_(pos) {}
        const Ring* ring_ = nullptr;
        Position pos_ = 0;
    };

    [[nodiscard]] auto spans() const noexcept {
        const auto range = visible_range();
        const auto first = range.sink.end == 0 ? range.window.begin : 0;
        return std::ranges::subrange(SpanIterator(this, first), SpanIterator(this, total_));
    }

    Location append(const KV& token) {
        if (in_spec()) {
            throw std::logic_error("use append_draft during speculation");
        }
        return write(token, false);
    }

    void begin_spec() {
        if (in_spec()) {
            throw std::logic_error("nested speculation");
        }
        spec_begin_ = total_;
    }

    Location append_draft(const KV& token) {
        require_spec();
        if (draft_size() == config_.max_draft) {
            throw std::length_error("draft limit reached");
        }
        return write(token, true);
    }

    // Rewind just the rejected suffix. Accepted records are already in place.
    void commit_accepted(std::size_t k) {
        require_spec();
        if (k > draft_size()) {
            throw std::out_of_range("accepted more than drafted");
        }
        while (draft_size() > k) {
            --total_;
            const auto index = slot(total_);
            const auto& entry = undo_[draft_size()];
            std::memcpy(data_.data() + index, entry.bytes.data(), sizeof(KV));
            tags_[index] = entry.previous;
        }
        spec_begin_.reset();
    }

    void rollback() { commit_accepted(0); }

    // Independently derive the last writer of every slot, including empty slots
    // and all entries that would be restored by a rollback.
    [[nodiscard]] bool verify_invariants() const noexcept {
        const auto& c = config_;
        if (!valid_geometry(c) || capacity() != c.sink_tokens + c.window_size ||
            tags_.size() != capacity() ||
            sink_pages_ != pages(c.sink_tokens, c.page_size) ||
            page_count_ != sink_pages_ + pages(c.window_size, c.page_size) ||
            undo_.size() != c.max_draft || committed_tokens() > total_ ||
            total_ - committed_tokens() > c.max_draft) {
            return false;
        }
        for (std::size_t i = 0; i < capacity(); ++i) {
            if (tags_[i] != last_writer(i, total_)) {
                return false;
            }
        }
        for (std::size_t i = 0; i < draft_size(); ++i) {
            const auto pos = committed_tokens() + i;
            if (undo_[i].previous != last_writer(slot(pos), pos)) {
                return false;
            }
        }
        const auto visible = (std::min<Position>)(total_, capacity());
        Position seen = 0;
        for (const auto s : spans()) {
            const auto expected = seen < c.sink_tokens ? seen : total_ - visible + seen;
            if (s.logical_begin != expected || s.physical_page >= page_count_ || s.count == 0) {
                return false;
            }
            const auto p = page(s.physical_page);
            if (s.slot_offset >= p.size() ||
                s.count != (std::min<Position>)(p.size() - s.slot_offset, visible - seen)) {
                return false;
            }
            const auto start = static_cast<std::size_t>(p.data() - data_.data()) + s.slot_offset;
            for (std::size_t i = 0; i < s.count; ++i) {
                if (tags_[start + i] != s.logical_begin + i) {
                    return false;
                }
            }
            seen += s.count;
        }
        return seen == visible;
    }

private:
    [[nodiscard]] Position last_writer(std::size_t index, Position total) const noexcept {
        if (index >= total) {
            return unused;
        }
        if (index < config_.sink_tokens) {
            return index;
        }
        const auto last = total - 1;
        return last - (last - index) % config_.window_size;
    }

    [[nodiscard]] std::size_t slot(Position pos) const noexcept {
        const auto sink = config_.sink_tokens;
        return pos < sink ? static_cast<std::size_t>(pos)
                          : sink + static_cast<std::size_t>((pos - sink) % config_.window_size);
    }

    [[nodiscard]] std::size_t checked_slot(Position pos) const {
        const auto index = slot(pos);
        if (pos >= total_ || tags_[index] != pos) {
            throw std::out_of_range("position is not visible");
        }
        return index;
    }

    [[nodiscard]] Location location(std::size_t index) const noexcept {
        const bool sink = index < config_.sink_tokens;
        const auto offset = sink ? index : index - config_.sink_tokens;
        return {(sink ? 0 : sink_pages_) + offset / config_.page_size,
                offset % config_.page_size};
    }

    [[nodiscard]] Span run(Position pos) const noexcept {
        const auto index = slot(pos);
        const auto loc = location(index);
        const auto end = index < config_.sink_tokens ? config_.sink_tokens : capacity();
        const auto left = (std::min)(end - index, config_.page_size - loc.slot_offset);
        const auto count = (std::min<Position>)(left, total_ - pos);
        return {pos, loc.physical_page, loc.slot_offset, static_cast<std::size_t>(count)};
    }

    void require_spec() const {
        if (!in_spec()) {
            throw std::logic_error("no active speculation");
        }
    }

    Location write(const KV& token, bool draft) {
        if (total_ == unused) {
            throw std::overflow_error("logical position exhausted");
        }
        const auto index = slot(total_);
        auto* const destination = data_.data() + index;
        if (draft) {
            auto& entry = undo_[draft_size()];
            entry.previous = tags_[index];
            std::memcpy(entry.bytes.data(), destination, sizeof(KV));
        }
        // token may alias the oldest record in this same ring.
        std::memmove(destination, std::addressof(token), sizeof(KV));
        tags_[index] = total_;
        ++total_;
        return location(index);
    }

    Config config_;
    std::size_t sink_pages_;
    std::size_t page_count_;
    std::vector<KV> data_;
    std::vector<Position> tags_;
    std::vector<Undo> undo_;
    Position total_ = 0;
    std::optional<Position> spec_begin_;
};

}  // namespace swa
