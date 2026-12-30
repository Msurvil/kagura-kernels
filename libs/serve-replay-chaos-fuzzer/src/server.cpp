#include "chaos/server.hpp"

#include <algorithm>
#include <stdexcept>

namespace chaos {

Violations Report::violations() const noexcept {
    return {active_slots != 0, leaked_pages != 0, open_fds != 0, wrong_status != 0,
            corrupt_frames != 0, schedule_errors != 0 || finished != requests};
}

namespace {
constexpr std::uint32_t page_size = 128;
constexpr std::uint32_t queue_depth = 2;

struct Slot {
    wire::Request owner;
    std::array<wire::Frame, queue_depth> queue{};
    std::uint32_t produced = 0;
    std::uint32_t queued = 0;
    std::uint32_t head = 0;
};

struct Lease {
    std::size_t slot = 0;
    std::uint32_t pages = 0;
    bool open = false;
    bool admitted = false;
};

struct Wake {
    Tick time;
    std::size_t index;
    bool operator>(const Wake& other) const noexcept {
        return time > other.time || (time == other.time && index > other.index);
    }
};

std::uint32_t token(std::uint32_t id, std::uint32_t prompt, std::uint32_t sequence) noexcept {
    return (id * 0x9e3779b9U) ^ (prompt + sequence * 0x85ebca6bU);
}

void record(Report& report, std::uint64_t value) noexcept {
    report.trace_hash = (report.trace_hash ^ value) * 0x100000001b3ULL;
}

struct InvariantOracle {
    static void observe(Report& report, const Event& e, const Result& result, wire::Frame frame) {
        const auto sequence = result.frames + 1;
        if (frame.id != e.id || frame.sequence != sequence ||
            frame.token != token(e.id, e.tokens, sequence)) {
            ++report.corrupt_frames;
        }
        record(report, frame.id);
        record(report, frame.sequence);
        record(report, frame.token);
    }

    // Compute expected outcomes directly from the script, independently of
    // parsing, queue state, wakeup order, and the server's release paths.
    static void finish(Report& report, const Event& e, const Result& result) {
        Status expected = Status::ok;
        Tick elapsed = (stream_tokens + 1) * e.read_every;
        auto frames = stream_tokens;
        switch (e.kind) {
        case Kind::disconnect:
            expected = Status::disconnected;
            elapsed = e.trigger * e.read_every;
            frames = e.trigger;
            break;
        case Kind::timeout:
            expected = Status::timeout;
            elapsed = e.trigger;
            frames = (elapsed - 1) / e.read_every;
            break;
        case Kind::bad_json:
        case Kind::bad_http:
            expected = e.kind == Kind::bad_json ? Status::bad_json : Status::bad_http;
            elapsed = 0;
            frames = 0;
            break;
        case Kind::bad_sse:
            expected = Status::bad_sse;
            elapsed = e.trigger * e.read_every;
            frames = e.trigger - 1;
            break;
        default:
            break;
        }
        if (result.status != expected) {
            ++report.wrong_status;
        }
        if (result.frames != frames || result.finished_at != e.at + elapsed) {
            ++report.schedule_errors;
        }
        ++report.finished;
        report.blocked_ticks += result.blocked_ticks;
        record(report, e.id);
        record(report, result.finished_at);
        record(report, static_cast<std::uint16_t>(result.status));
        record(report, result.blocked_ticks);
    }
};
} // namespace

struct MockStreamingServer::Storage {
    std::vector<Slot> slots;
    std::vector<Lease> leases;
    std::vector<std::size_t> free_slots;
    std::vector<Wake> pending;
    std::vector<Result> outcomes;
    Report report;
    Injection injection;
    std::uint64_t live_pages = 0;

    explicit Storage(std::size_t capacity) : slots(capacity), leases(capacity) {
        free_slots.reserve(capacity);
        pending.reserve(capacity);
        outcomes.reserve(capacity);
    }

    void reset(std::size_t count, Injection fault) {
        if (count > slots.size()) {
            throw std::length_error("replay exceeds server capacity");
        }
        report = {};
        report.requests = count;
        injection = fault;
        live_pages = 0;
        outcomes.clear();
        outcomes.resize(count);
        pending.clear();
        free_slots.clear();
        for (auto i = count; i > 0; --i) {
            slots[i - 1] = {};
            leases[i - 1] = {};
            free_slots.push_back(i - 1);
        }
    }

    bool inject(Fault fault, const Event& e) noexcept {
        if (injection.fault != fault || report.injected_client != 0 ||
            (injection.target != 0 && injection.target != e.id)) {
            return false;
        }
        report.injected_client = e.id;
        return true;
    }

    void reserve_pages(Lease& lease, std::uint32_t tokens) noexcept {
        const auto pages = (tokens + page_size - 1) / page_size;
        live_pages += pages - lease.pages;
        lease.pages = pages;
        report.peak_pages = std::max(report.peak_pages, live_pages);
    }

    Status accept(const Event& e, Lease& lease) {
        ++report.coverage[static_cast<std::size_t>(e.kind)][e.tokens == huge_tokens ? 1 : 0];
        record(report, e.at);
        record(report, e.id);
        record(report, e.tokens);
        lease.open = true;
        wire::Request parsed;
        const auto message = wire::request(e);
        const auto status = wire::parse_request(message.view(), parsed);
        if (status != Status::ok) {
            return status;
        }

        lease.admitted = true;
        lease.slot = free_slots.back();
        free_slots.pop_back();
        auto& slot = slots[lease.slot];
        slot = {};
        slot.owner = parsed;
        report.peak_slots = std::max(report.peak_slots, report.requests - free_slots.size());
        reserve_pages(lease, parsed.tokens);
        return Status::ok;
    }

    void close(const Event& e, Lease& lease, Result& result, Tick now, Status status) {
        const bool malformed = status == Status::bad_json || status == Status::bad_http ||
                               status == Status::bad_sse;
        result.status = malformed && inject(Fault::wrong_error, e) ? Status::ok : status;
        result.finished_at = now;
        if (lease.admitted) {
            if (!inject(Fault::slot_leak, e)) {
                slots[lease.slot].owner = {};
                free_slots.push_back(lease.slot);
            }
            if (!inject(Fault::page_leak, e)) {
                live_pages -= lease.pages;
                lease.pages = 0;
            }
        }
        if (!inject(Fault::fd_leak, e)) {
            lease.open = false;
        }
        InvariantOracle::finish(report, e, result);
    }

    void produce(Slot& slot, Lease& lease, Result& result) {
        if (slot.produced > stream_tokens) {
            return;
        }
        if (slot.queued == queue_depth) {
            ++result.blocked_ticks;
            return;
        }
        const auto sequence = ++slot.produced;
        wire::Frame frame{};
        if (sequence <= stream_tokens) {
            const auto [id, prompt] = slot.owner;
            frame = {id, sequence, token(id, prompt, sequence)};
            reserve_pages(lease, prompt + sequence);
        }
        slot.queue[(slot.head + slot.queued) % queue_depth] = frame;
        ++slot.queued;
    }

    // A routing fault needs two live streams and a visible data frame.
    void misroute(const Event& e, wire::Frame& frame) {
        if (report.requests - free_slots.size() <= 1 || !inject(Fault::cross_client, e)) {
            return;
        }
        for (std::size_t i = 0; i < report.requests; ++i) {
            const auto& other = slots[i].owner;
            if (other.id != 0 && other.id != e.id) {
                frame.id = other.id;
                frame.token = token(other.id, other.tokens, frame.sequence);
                return;
            }
        }
    }

    bool advance(const Event& e, Lease& lease, Result& result, Tick now) {
        const Tick elapsed = now - e.at;
        if (elapsed == 0) {
            const auto status = accept(e, lease);
            if (status != Status::ok) {
                close(e, lease, result, now, status);
                return false;
            }
            return true;
        }
        if (e.kind == Kind::timeout && elapsed >= e.trigger) {
            close(e, lease, result, now, Status::timeout);
            return false;
        }

        auto& slot = slots[lease.slot];
        produce(slot, lease, result);
        if (elapsed % e.read_every != 0 || slot.queued == 0) {
            return true;
        }
        auto frame = slot.queue[slot.head];
        slot.head = (slot.head + 1) % queue_depth;
        --slot.queued;
        const bool malformed = e.kind == Kind::bad_sse && frame.sequence == e.trigger;
        if (frame.id != 0 && !malformed) {
            misroute(e, frame);
        }
        wire::Frame parsed;
        const auto status = frame.id == 0 ? wire::parse_data(wire::done, parsed) :
            wire::parse_data(wire::data(frame, malformed, e.mutation).view(), parsed);
        if (status != Status::ok || parsed.id == 0) {
            close(e, lease, result, now, status);
            return false;
        }
        InvariantOracle::observe(report, e, result, parsed);
        ++result.frames;
        if (e.kind == Kind::disconnect && result.frames == e.trigger) {
            close(e, lease, result, now, Status::disconnected);
            return false;
        }
        return true;
    }

    Report run(std::span<const Event> events, Injection fault) {
        reset(events.size(), fault);
        // Input order already gives a valid min heap. One wake per client
        // bounds storage even with long gaps between groups of arrivals.
        for (std::size_t i = 0; i < events.size(); ++i) {
            pending.push_back({events[i].at, i});
        }
        const auto later = [](Wake left, Wake right) { return left > right; };
        while (!pending.empty()) {
            std::pop_heap(pending.begin(), pending.end(), later);
            const auto [now, i] = pending.back();
            pending.pop_back();
            if (advance(events[i], leases[i], outcomes[i], now)) {
                pending.push_back({now + 1, i});
                std::push_heap(pending.begin(), pending.end(), later);
            }
        }
        // Audit ownership independently of peak and allocation counters.
        for (std::size_t i = 0; i < events.size(); ++i) {
            report.active_slots += slots[i].owner.id != 0;
            report.open_fds += leases[i].open;
            report.leaked_pages += leases[i].pages;
        }
        return report;
    }
};

MockStreamingServer::MockStreamingServer(std::size_t capacity) {
    if (capacity > max_requests) {
        throw std::length_error("server capacity too large");
    }
    storage_ = std::make_unique<Storage>(capacity);
}

MockStreamingServer::~MockStreamingServer() = default;

Report MockStreamingServer::replay(std::span<const Event> events, Injection injection) {
    validate(events, injection);
    return storage_->run(events, injection);
}

std::span<const Result> MockStreamingServer::results() const noexcept {
    return storage_->outcomes;
}

} // namespace chaos
