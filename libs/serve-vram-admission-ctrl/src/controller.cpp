#include <admission/controller.hpp>

#include "token_bucket.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace admission {

Millis monotonic_ms() noexcept {
    using namespace std::chrono;
    return static_cast<Millis>(duration_cast<milliseconds>(
        steady_clock::now().time_since_epoch()).count());
}

namespace {

using Index = std::uint32_t;
constexpr Index end_index = UINT32_MAX;
constexpr auto lane(Priority p) noexcept { return static_cast<std::size_t>(p); }
constexpr std::size_t lane_count = 3;

struct List {
    Index first = end_index;
    Index last = end_index;
};

struct Node {
    View view;
    std::uint32_t cost = 0;
    std::uint64_t generation = 0;
    Millis arrival = 0;
    Millis first_pause = 0;
    bool swapped = false;
    Index prev = end_index;
    Index next = end_index;
};

std::size_t storage_size(const Config& c, const SwapHooks& hooks) {
    // Paused work has its own bounded storage. While any work is paused no
    // fresh Batch can start, so active Batch plus paused never exceeds the slot cap.
    const auto count = std::uint64_t{2} * c.max_concurrency + c.max_queue_depth;
    if (count > end_index || !c.max_concurrency || !c.low_watermark ||
        c.low_watermark >= c.high_watermark || c.high_watermark > c.max_kv_pages ||
        !c.tokens_per_second || !c.burst_tokens || !c.aging_interval_ms ||
        !c.service_time_ms || (hooks.swap_out == nullptr) != (hooks.swap_in == nullptr)) {
        throw std::invalid_argument("Invalid admission controller configuration");
    }
    return static_cast<std::size_t>(count);
}

std::uint64_t footprint(const View& v) noexcept {
    return std::uint64_t{v.pages} + v.reserved_output_pages;
}

} // namespace

struct Controller::Impl {
    const Config config;
    const SwapHooks hooks;
    std::mutex mutex;
    std::vector<Node> nodes;
    Index free_head = 0;
    std::array<List, lane_count> waiting{};
    List batches;
    List paused;
    Snapshot stats;
    detail::TokenBucket bucket;
    Millis now = 0;
    std::uint64_t serial = 0;
    std::uint64_t waiting_cost = 0;
    bool recovering = false;

    Impl(Config c, SwapHooks h)
        : config(c), hooks(h), nodes(storage_size(c, h)), bucket(c) {
        for (Index i = 1; i < nodes.size(); ++i) {
            nodes[i - 1].next = i;
        }
    }

    void advance(Millis time) noexcept {
        if (time > now) {
            bucket.refill(time - now);
            now = time;
        }
    }

    Ticket ticket(Index i) const noexcept { return {i, nodes[i].generation}; }

    bool valid(Ticket t) const noexcept {
        return t.slot < nodes.size() && nodes[t.slot].generation == t.generation &&
               nodes[t.slot].view.state != State::Gone;
    }

    Index acquire(Request r) noexcept {
        assert(free_head != end_index);
        const Index i = free_head;
        auto& n = nodes[i];
        free_head = n.next;
        n = Node{};
        n.view = {State::Queued, r.priority, r.input_pages, r.reserved_output_pages};
        n.cost = r.token_cost;
        n.generation = ++serial;
        n.arrival = now;
        return i;
    }

    void recycle(Index i) noexcept {
        nodes[i].view.state = State::Gone;
        nodes[i].next = free_head;
        free_head = i;
    }

    void append(List& list, Index i) noexcept {
        auto& n = nodes[i];
        n.prev = list.last;
        n.next = end_index;
        if (list.last == end_index) {
            list.first = i;
        } else {
            nodes[list.last].next = i;
        }
        list.last = i;
    }

    void unlink(List& list, Index i) noexcept {
        const auto& n = nodes[i];
        if (n.prev == end_index) {
            list.first = n.next;
        } else {
            nodes[n.prev].next = n.next;
        }
        if (n.next == end_index) {
            list.last = n.prev;
        } else {
            nodes[n.next].prev = n.prev;
        }
    }

    std::uint64_t committed() const noexcept {
        return std::uint64_t{stats.active_pages} + stats.reserved_output_pages;
    }

    void record_peak() noexcept {
        assert(committed() <= config.max_kv_pages);
        assert(stats.active_reqs <= config.max_concurrency);
        stats.peak_kv_pages = (std::max)(stats.peak_kv_pages,
                                         static_cast<std::uint32_t>(committed()));
    }

    void activate(Index i) noexcept {
        auto& n = nodes[i];
        const bool resume = n.view.state == State::Paused;
        if (resume) {
            unlink(paused, i);
            --stats.paused;
            ++stats.resumptions;
        } else {
            bucket.pay(n.cost);
            ++stats.admitted;
        }
        n.view.state = State::Active;
        ++stats.active_reqs;
        stats.active_pages += n.view.pages;
        stats.reserved_output_pages += n.view.reserved_output_pages;
        if (n.view.priority == Priority::Batch) {
            append(batches, i);
        }
        record_peak();
        if (resume && hooks.swap_in) {
            hooks.swap_in(hooks.context, ticket(i), n.view);
        }
    }

    void deactivate(Index i) noexcept {
        const auto& v = nodes[i].view;
        if (v.priority == Priority::Batch) {
            unlink(batches, i);
        }
        --stats.active_reqs;
        stats.active_pages -= v.pages;
        stats.reserved_output_pages -= v.reserved_output_pages;
    }

    void pause(Index i) noexcept {
        auto& n = nodes[i];
        if (hooks.swap_out) {
            hooks.swap_out(hooks.context, ticket(i), n.view);
        }
        deactivate(i);
        n.view.state = State::Paused;
        if (!n.swapped) {
            n.first_pause = now;
            n.swapped = true;
        }
        append(paused, i);
        ++stats.paused;
        ++stats.preemptions;
        recovering = false;
    }

    void resume_if_possible() noexcept {
        if (stats.active_pages < config.low_watermark) {
            recovering = true;
        }
        while (recovering && paused.first != end_index &&
               stats.active_reqs < config.max_concurrency) {
            const auto& v = nodes[paused.first].view;
            // Permit an oversized job to run by itself. Never relax the hard cap.
            if (committed() + footprint(v) > config.max_kv_pages ||
                (stats.active_reqs && std::uint64_t{stats.active_pages} + v.pages >
                                          config.high_watermark)) {
                break;
            }
            activate(paused.first);
        }
        if (!stats.paused) {
            recovering = false;
        }
    }

    std::size_t rank(Index i) const noexcept {
        const auto& n = nodes[i];
        const auto base = lane(n.view.priority);
        const auto promotions = (now - n.arrival) / config.aging_interval_ms;
        return promotions >= base ? 0 : base - static_cast<std::size_t>(promotions);
    }

    Index next_waiter() const noexcept {
        // Within a lane, later arrivals can never outrank its head.
        Index best = end_index;
        for (const auto& list : waiting) {
            const auto i = list.first;
            if (i == end_index) {
                continue;
            }
            if (best == end_index || rank(i) < rank(best) ||
                (rank(i) == rank(best) && nodes[i].generation < nodes[best].generation)) {
                best = i;
            }
        }
        return best;
    }

    bool fits(const View& v) const noexcept {
        if (stats.active_reqs >= config.max_concurrency ||
            committed() + footprint(v) > config.max_kv_pages) {
            return false;
        }
        if (!stats.paused) {
            return true;
        }
        // Leave a path for recovery under sustained arrivals. After one interval
        // the oldest swap gets exclusive access to the next available capacity.
        return v.priority != Priority::Batch &&
               now - nodes[paused.first].first_pause < config.aging_interval_ms &&
               std::uint64_t{stats.active_pages} + v.pages <= config.high_watermark;
    }

    void dequeue(Index i) noexcept {
        unlink(waiting[lane(nodes[i].view.priority)], i);
        waiting_cost -= nodes[i].cost;
        --stats.queued;
    }

    void dispatch() noexcept {
        if (stats.paused) {
            resume_if_possible();
        }
        while (stats.queued && stats.active_reqs < config.max_concurrency) {
            const auto i = next_waiter();
            const auto& n = nodes[i];
            if (!fits(n.view) || !bucket.can_pay(n.cost)) {
                break;
            }
            dequeue(i);
            activate(i);
        }
    }

    Decision admit(Request r) noexcept {
        const auto pages = std::uint64_t{r.input_pages} + r.reserved_output_pages;
        if (lane(r.priority) >= lane_count || pages == 0 || pages > config.max_kv_pages ||
            !r.token_cost || r.token_cost > config.burst_tokens) {
            return {Outcome::InvalidRequest, {}, 0};
        }
        dispatch();
        const View v{State::Queued, r.priority, r.input_pages, r.reserved_output_pages};
        const bool turn = !stats.queued || lane(r.priority) < rank(next_waiter());
        const bool room = fits(v);
        if (turn && room && bucket.can_pay(r.token_cost)) {
            const Index i = acquire(r);
            activate(i);
            return {Outcome::Admitted, ticket(i), 0};
        }
        const auto waves = std::uint64_t{stats.queued} / config.max_concurrency + 1;
        const auto delay = (std::max)(bucket.delay(waiting_cost + r.token_cost),
                                      turn && room ? 0 : waves * config.service_time_ms);
        if (stats.queued >= config.max_queue_depth) {
            ++stats.rejected;
            return {Outcome::RejectedRetryAfter, {}, delay};
        }
        const Index i = acquire(r);
        append(waiting[lane(r.priority)], i);
        waiting_cost += r.token_cost;
        ++stats.queued;
        stats.peak_queue_depth = (std::max)(stats.peak_queue_depth, stats.queued);
        return {Outcome::Queued, ticket(i), delay};
    }

    bool can_pause(Index i, Index growing) const noexcept {
        const auto& n = nodes[i];
        return i != growing && (!n.swapped || now - n.first_pause < config.aging_interval_ms);
    }

    bool grow(Index i, std::uint32_t pages) noexcept {
        auto& v = nodes[i].view;
        const auto converted = (std::min)(pages, v.reserved_output_pages);
        const auto extra = pages - converted;
        if (footprint(v) + extra > config.max_kv_pages) {
            return false;
        }
        auto resident = std::uint64_t{stats.active_pages} + pages;
        auto total = committed() + extra;
        // Plan the entire eviction before moving anything. Most growth is
        // already reserved and below the high watermark, requiring no scan.
        Index stop = batches.last;
        while (pages && stop != end_index &&
               (resident > config.high_watermark || total > config.max_kv_pages)) {
            if (can_pause(stop, i)) {
                resident -= nodes[stop].view.pages;
                total -= footprint(nodes[stop].view);
            }
            stop = nodes[stop].prev;
        }
        if (total > config.max_kv_pages) {
            return false;
        }
        for (Index j = batches.last; j != stop;) {
            const auto previous = nodes[j].prev;
            if (can_pause(j, i)) {
                pause(j);
            }
            j = previous;
        }
        v.reserved_output_pages -= converted;
        v.pages += pages;
        stats.reserved_output_pages -= converted;
        stats.active_pages += pages;
        record_peak();
        dispatch();
        return true;
    }
};

Controller::Controller(Config config, SwapHooks hooks)
    : impl_(std::make_unique<Impl>(config, hooks)) {}

Controller::~Controller() = default;

Decision Controller::try_admit(Request request, Millis now) {
    auto& s = *impl_;
    const std::lock_guard lock(s.mutex);
    s.advance(now);
    return s.admit(request);
}

void Controller::tick(Millis now) {
    auto& s = *impl_;
    const std::lock_guard lock(s.mutex);
    s.advance(now);
    s.dispatch();
}

bool Controller::release(Ticket ticket, Millis now) {
    auto& s = *impl_;
    const std::lock_guard lock(s.mutex);
    if (!s.valid(ticket)) {
        return false;
    }
    s.advance(now);
    const auto i = ticket.slot;
    switch (s.nodes[i].view.state) {
    case State::Queued:
        s.dequeue(i);
        break;
    case State::Paused:
        s.unlink(s.paused, i);
        --s.stats.paused;
        break;
    case State::Active:
        s.deactivate(i);
        break;
    case State::Gone:
        return false;
    }
    s.recycle(i);
    s.dispatch();
    return true;
}

bool Controller::grow(Ticket ticket, std::uint32_t pages, Millis now) {
    auto& s = *impl_;
    const std::lock_guard lock(s.mutex);
    if (!s.valid(ticket) || s.nodes[ticket.slot].view.state != State::Active) {
        return false;
    }
    s.advance(now);
    return s.grow(ticket.slot, pages);
}

bool Controller::shrink(Ticket ticket, std::uint32_t pages, Millis now) {
    auto& s = *impl_;
    const std::lock_guard lock(s.mutex);
    if (!s.valid(ticket)) {
        return false;
    }
    auto& v = s.nodes[ticket.slot].view;
    if (v.state != State::Active || pages > v.pages) {
        return false;
    }
    s.advance(now);
    v.pages -= pages;
    s.stats.active_pages -= pages;
    s.dispatch();
    return true;
}

View Controller::inspect(Ticket ticket) const {
    auto& s = *impl_;
    const std::lock_guard lock(s.mutex);
    return s.valid(ticket) ? s.nodes[ticket.slot].view : View{};
}

Snapshot Controller::snapshot() const {
    auto& s = *impl_;
    const std::lock_guard lock(s.mutex);
    auto result = s.stats;
    result.available_millitokens = s.bucket.balance();
    return result;
}

} // namespace admission
