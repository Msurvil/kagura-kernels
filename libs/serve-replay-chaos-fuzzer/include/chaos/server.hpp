#pragma once

#include "chaos/protocol.hpp"

#include <array>
#include <memory>

namespace chaos {

struct Result {
    Status status = Status::ok;
    Tick finished_at = 0;
    std::uint32_t frames = 0;
    std::uint32_t blocked_ticks = 0;
    bool operator==(const Result&) const = default;
};

struct Violations {
    bool slots, pages, descriptors, statuses, responses, scheduling;
    bool operator==(const Violations&) const = default;
};

struct Report {
    std::size_t requests = 0;
    std::size_t finished = 0;
    std::size_t active_slots = 0;
    std::uint64_t leaked_pages = 0;
    std::size_t open_fds = 0;
    std::size_t peak_slots = 0;
    std::uint64_t peak_pages = 0;
    std::size_t wrong_status = 0;
    std::size_t corrupt_frames = 0;
    std::size_t schedule_errors = 0;
    std::uint32_t injected_client = 0;
    std::uint64_t blocked_ticks = 0;
    std::uint64_t trace_hash = 0xcbf29ce484222325ULL;
    // Rows follow Kind, columns are 32 and 32768 prompt tokens.
    std::array<std::array<std::size_t, 2>, static_cast<std::size_t>(Kind::count)> coverage{};

    Violations violations() const noexcept;
    bool ok() const noexcept { return violations() == Violations{}; }
    bool operator==(const Report&) const = default;
};

// Owns reusable storage for an entire replay. Each call starts from empty
// state. The results view stays valid until the next replay or destruction.
class MockStreamingServer {
public:
    explicit MockStreamingServer(std::size_t capacity);
    ~MockStreamingServer();
    MockStreamingServer(const MockStreamingServer&) = delete;
    MockStreamingServer& operator=(const MockStreamingServer&) = delete;

    Report replay(std::span<const Event> events, Injection injection = {});
    Report replay(const Script& script) { return replay(script.events, script.injection); }
    std::span<const Result> results() const noexcept;

private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};

} // namespace chaos
