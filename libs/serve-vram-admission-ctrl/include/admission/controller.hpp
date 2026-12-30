#pragma once

#include <cstdint>
#include <memory>

namespace admission {

using Millis = std::uint64_t;
Millis monotonic_ms() noexcept;

enum class Priority : std::uint8_t { Interactive, Batch, Background };
enum class Outcome : std::uint8_t { Admitted, Queued, RejectedRetryAfter, InvalidRequest };
enum class State : std::uint8_t { Gone, Queued, Active, Paused };

struct Config {
    std::uint32_t max_kv_pages = 4096;
    std::uint32_t high_watermark = 3584; // Resident pages, exclusive trigger.
    std::uint32_t low_watermark = 3072;
    std::uint32_t max_concurrency = 64;
    std::uint32_t max_queue_depth = 256;
    std::uint32_t tokens_per_second = 1000;
    std::uint32_t burst_tokens = 64;
    std::uint32_t aging_interval_ms = 100;
    std::uint32_t service_time_ms = 20; // Estimate used for wait hints.
};

struct Request {
    Priority priority = Priority::Interactive;
    std::uint32_t input_pages = 0;
    std::uint32_t reserved_output_pages = 0;
    std::uint32_t token_cost = 1;
};

// Tickets belong to a single controller. Slot reuse invalidates old tickets.
struct Ticket {
    std::uint32_t slot = UINT32_MAX;
    std::uint64_t generation = 0;
    friend bool operator==(Ticket, Ticket) = default;
};

struct Decision {
    Outcome outcome;
    Ticket ticket;
    Millis wait_ms; // Queue estimate or retry delay. Zero on success or invalid input.
};

struct View {
    State state = State::Gone;
    Priority priority = Priority::Interactive;
    std::uint32_t pages = 0;
    std::uint32_t reserved_output_pages = 0;
};

struct Snapshot {
    std::uint32_t active_reqs = 0;
    std::uint32_t active_pages = 0;
    std::uint32_t reserved_output_pages = 0;
    std::uint32_t queued = 0;
    std::uint32_t paused = 0;
    std::uint32_t peak_kv_pages = 0; // Includes reservations.
    std::uint32_t peak_queue_depth = 0;
    std::uint64_t available_millitokens = 0;
    std::uint64_t admitted = 0; // Initial activations, including queue promotions.
    std::uint64_t rejected = 0;
    std::uint64_t preemptions = 0;
    std::uint64_t resumptions = 0;
};

// Optional synchronous handoff. Hooks run under the controller lock. They must
// complete the move before returning and must never call back into the controller.
struct SwapHooks {
    using Move = void (*)(void*, Ticket, View) noexcept;
    void* context = nullptr;
    Move swap_out = nullptr;
    Move swap_in = nullptr;
};

class Controller {
public:
    explicit Controller(Config config = {}, SwapHooks hooks = {});
    ~Controller();
    Controller(const Controller&) = delete;
    Controller& operator=(const Controller&) = delete;

    [[nodiscard]] Decision try_admit(Request request, Millis now = monotonic_ms());
    // Call on timer expiry when no arrivals or completions are driving dispatch.
    void tick(Millis now = monotonic_ms());
    // Complete active work or cancel queued / swapped work.
    bool release(Ticket ticket, Millis now = monotonic_ms());
    // Acquire permission before allocating decode pages. Failure leaves all
    // request states and memory commitments unchanged.
    [[nodiscard]] bool grow(Ticket ticket, std::uint32_t pages, Millis now = monotonic_ms());
    [[nodiscard]] bool shrink(Ticket ticket, std::uint32_t pages, Millis now = monotonic_ms());
    [[nodiscard]] View inspect(Ticket ticket) const;
    [[nodiscard]] Snapshot snapshot() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace admission
