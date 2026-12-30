#include <gla/planner.hpp>

#include <algorithm>
#include <bit>
#include <limits>

namespace gla {
namespace {

using std::size_t;
constexpr auto limit = std::numeric_limits<size_t>::max();

bool intersects(const Interval& a, const Interval& b) noexcept {
    return a.first <= b.last && b.first <= a.last;
}

// Check both additions, including the padding needed for the starting address.
bool place_after(const Interval& t, size_t floor, size_t& offset) noexcept {
    const auto mask = t.alignment - 1;
    if (floor > limit - mask) return false;
    offset = (floor + mask) & ~mask;
    return t.bytes <= limit - offset;
}

enum class Order { start, size, alignment };

struct Planner {
    std::span<const Interval> ranges;
    std::span<size_t> output;
    std::span<Scratch> work;
    Result result{};
    size_t count = 0;
    bool found = false;

    // id is indexed by traversal rank. offset and next are indexed by tensor ID.
    void order_by(Order order) noexcept {
        std::sort(work.data(), work.data() + count, [&](const Scratch& x, const Scratch& y) {
            const auto& a = ranges[x.id];
            const auto& b = ranges[y.id];
            if (order == Order::start && a.first != b.first) return a.first < b.first;
            if (order == Order::alignment && a.alignment != b.alignment)
                return a.alignment > b.alignment;
            if (a.bytes != b.bytes) return a.bytes > b.bytes;
            if (a.alignment != b.alignment) return a.alignment > b.alignment;
            if (a.first != b.first) return a.first < b.first;
            if (a.last != b.last) return a.last > b.last;
            return x.id < y.id;
        });
    }

    // At each birth, sum the bytes in the live clique, ignoring padding.
    bool measure_live_bytes() noexcept {
        size_t head = ranges.size();
        size_t live = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto id = work[i].id;
            const auto& t = ranges[id];
            auto* link = &head;
            while (*link != ranges.size()) {
                const auto other = *link;
                if (ranges[other].last < t.first) {
                    live -= ranges[other].bytes;
                    *link = work[other].next;
                } else {
                    link = &work[other].next;
                }
            }
            if (t.bytes > limit - live) return false;
            live += t.bytes;
            result.lower_bound = std::max(result.lower_bound, live);
            work[id].next = head;
            head = id;
        }
        return true;
    }

    void save(size_t peak) noexcept {
        found = true;
        result.peak_bytes = peak;
        result.optimal = peak == result.lower_bound;
        for (size_t id = 0; id < ranges.size(); ++id)
            output[id] = ranges[id].bytes ? work[id].offset : 0;
    }

    // Keep a list sorted by byte offset. Only chronological traversal can
    // permanently unlink an expired interval.
    void color(bool chronological) noexcept {
        size_t head = ranges.size();
        size_t peak = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto id = work[i].id;
            const auto& t = ranges[id];
            size_t pos = 0;
            auto* link = &head;
            auto* insert = &head;
            while (*link != ranges.size()) {
                const auto other = *link;
                const auto& r = ranges[other];
                auto& slot = work[other];
                if (chronological && r.last < t.first) {
                    *link = slot.next;
                    continue;
                }
                if (pos + t.bytes <= slot.offset) break;
                const auto end = slot.offset + r.bytes;
                if (pos < end && intersects(t, r) && !place_after(t, end, pos)) return;
                link = &slot.next;
                // A nonconflicting neighbor may start above pos. Remember
                // the last predecessor so insertion needs no second scan.
                if (slot.offset < pos) insert = link;
            }
            peak = std::max(peak, pos + t.bytes);
            if (found && peak >= result.peak_bytes) return;
            work[id].offset = pos;
            work[id].next = *insert;
            *insert = id;
        }
        save(peak);
    }

    // Every feasible layout induces an order by offset. For each such order,
    // placing a tensor just above all previous conflicts can only move it down.
    // Walk the prefix tree iteratively, using next as a membership flag.
    void search(size_t budget) noexcept {
        for (auto& slot : work) slot.next = 0;
        size_t depth = 0;
        work[depth].id = 0;
        while (!result.optimal) {
            auto& id = work[depth].id;
            while (id < ranges.size() && (!ranges[id].bytes || work[id].next)) ++id;
            if (id == ranges.size()) {
                if (!depth) {
                    result.optimal = found;
                    return;
                }
                auto& previous = work[--depth].id;
                work[previous].next = 0;
                ++previous;
                continue;
            }
            if (!budget) return;
            --budget;
            size_t floor = 0;
            size_t peak = 0;
            for (size_t i = 0; i < depth; ++i) {
                const auto other = work[i].id;
                const auto end = work[other].offset + ranges[other].bytes;
                peak = std::max(peak, end);
                if (intersects(ranges[id], ranges[other])) floor = std::max(floor, end);
            }
            if (place_after(ranges[id], floor, work[id].offset)) {
                peak = std::max(peak, work[id].offset + ranges[id].bytes);
                if (!found || peak < result.peak_bytes) {
                    if (depth + 1 < count) {
                        work[id].next = 1;
                        work[++depth].id = 0;
                        continue;
                    }
                    save(peak);
                }
            }
            ++id;
        }
    }

    Result run(size_t budget) noexcept {
        bool same_size = true;
        bool same_alignment = true;
        for (size_t id = 0; id < ranges.size(); ++id) {
            const auto& t = ranges[id];
            if (t.first > t.last) return {Status::invalid_interval};
            if (!std::has_single_bit(t.alignment)) return {Status::invalid_alignment};
            if (!t.bytes) continue;
            work[count++].id = id;
            const auto& first = ranges[work[0].id];
            same_size &= t.bytes == first.bytes;
            same_alignment &= t.alignment == first.alignment;
            result.alignment = std::max(result.alignment, t.alignment);
        }
        if (!count) {
            save(0);
            return result;
        }
        order_by(Order::start);
        if (!measure_live_bytes()) return {Status::overflow};
        color(true);
        // Equal sizes and alignments reduce to ordinary interval coloring.
        if (same_size && same_alignment) {
            result.optimal = found;
        } else {
            if (!result.optimal) {
                order_by(Order::size);
                color(false);
            }
            if (!result.optimal && !same_alignment && !same_size) {
                order_by(Order::alignment);
                color(false);
            }
            if (!result.optimal && budget) search(budget);
        }
        if (!found) return {Status::overflow};
        return result;
    }
};

} // namespace

Result plan(std::span<const Interval> intervals, std::span<size_t> offsets,
            std::span<Scratch> scratch, size_t search_budget) noexcept {
    const auto n = intervals.size();
    if (offsets.size() < n || scratch.size() < n) return {Status::insufficient_storage};
    return Planner{intervals, offsets.first(n), scratch.first(n)}.run(search_budget);
}

} // namespace gla
