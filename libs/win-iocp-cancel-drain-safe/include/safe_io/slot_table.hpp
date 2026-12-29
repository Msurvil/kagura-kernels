#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace safe_io {

enum class State : std::uint8_t { Free, Armed, InFlight, Canceling, Quarantined };
enum class Outcome { success, aborted, failed };
enum class SubmitResult { accepted, full, closed, invalid };

struct Ticket {
    std::uint32_t slot;
    std::uint32_t generation;
    std::uint32_t sequence;
    friend bool operator==(Ticket, Ticket) = default;
};

struct Request {
    Ticket ticket;
    std::uint64_t offset;
    std::span<std::byte> buffer;
};

struct Completion {
    Ticket ticket;
    std::uint64_t offset;
    Outcome outcome;
    std::uint32_t error;
    // Borrowed only for the duration of the callback.
    std::span<const std::byte> data;
};

using Handler = void (*)(void*, const Completion&) noexcept;

struct Snapshot {
    State state;
    Ticket ticket;
};

struct Statistics {
    std::uint64_t accepted;
    std::uint64_t succeeded;
    std::uint64_t aborted;
    std::uint64_t failed;
    std::uint64_t invalid_packets;
};

class SafeIoSlotTable;

class Backend {
public:
    virtual ~Backend() = default;
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

protected:
    Backend() = default;
    // A packet ends all backend access to the buffer. May run inside issue/cancel.
    bool deliver(Ticket, Outcome, std::size_t bytes = 0, std::uint32_t error = 0) noexcept;

private:
    friend class SafeIoSlotTable;
    SafeIoSlotTable* table_ = nullptr;
    virtual void start(std::uint32_t capacity) = 0;
    // Zero promises exactly one packet. A nonzero error promises no packet.
    virtual std::uint32_t issue(Request) noexcept = 0;
    virtual void cancel(std::uint32_t slot) noexcept = 0;
    virtual void begin_drain() noexcept {}
    // Join all packet producers. Also called after a partially failed start.
    virtual void stop() noexcept = 0;
};

class SafeIoSlotTable final {
public:
    SafeIoSlotTable(std::size_t capacity, std::size_t buffer_size,
                    std::unique_ptr<Backend>, Handler = nullptr, void* context = nullptr);
    ~SafeIoSlotTable();
    SafeIoSlotTable(const SafeIoSlotTable&) = delete;
    SafeIoSlotTable& operator=(const SafeIoSlotTable&) = delete;

    // Every accepted request produces one callback, possibly before this returns.
    [[nodiscard]] SubmitResult try_submit(std::uint32_t generation, std::uint64_t offset,
                                          std::size_t bytes) noexcept;
    // Returns the number of newly claimed cancellations. Never waits for packets.
    std::size_t cancel_generation(std::uint32_t generation) noexcept;
    // Permanently close admission. Do not invoke on a callback or backend thread.
    void drain_all_before_destroy() noexcept;

    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint64_t inflight() const noexcept { return inflight_.load(); }
    [[nodiscard]] std::optional<Snapshot> inspect(std::size_t index) const noexcept;
    [[nodiscard]] Statistics statistics() const noexcept;

private:
    friend class Backend;
    struct Slot;
    using Word = std::uint64_t;
    bool deliver(Ticket, Outcome, std::size_t, std::uint32_t) noexcept;
    void release_final(Slot&) noexcept;
    void dispatch_cancel(std::uint32_t, Word) noexcept;
    bool claim_cancel(std::uint32_t, std::optional<std::uint32_t>) noexcept;
    void leave_submission() noexcept;

    std::uint32_t capacity_;
    std::size_t buffer_size_;
    std::unique_ptr<Slot[]> slots_;
    std::unique_ptr<std::byte[]> storage_;
    std::unique_ptr<Backend> backend_;
    Handler handler_;
    void* context_;

    std::atomic<Word> admission_{0};
    std::atomic<bool> stopped_{false};
    std::atomic<Word> cursor_{0};
    std::atomic<Word> inflight_{0};
    std::atomic<Word> accepted_{0}, succeeded_{0}, aborted_{0}, failed_{0}, invalid_{0};
};

} // namespace safe_io
