#pragma once

#include <cstdint>

namespace draft_promo {

enum class Stream { Transfer, Compute };

struct Fence {
    Stream stream{};
    std::uint64_t sequence{}; // Zero is never issued.
    explicit operator bool() const noexcept { return sequence != 0; }
};

// A callback receives the physical destination and the logical identity together.
struct Access {
    std::uint32_t layer;
    std::uint32_t slot;
    std::uint32_t expert;
    std::uint64_t round;
};

struct Work {
    using Callback = void (*)(void*, Access) noexcept;
    Callback callback{};
    void* context{};
    std::uint64_t ticks{1}; // Simulated execution time.
};

struct Job {
    Access access;
    Work work;
    void execute() const noexcept { work.callback(work.context, access); }
};

// One submitting thread. Each stream completes a FIFO prefix. A successful
// submission publishes all prior host writes to the worker. Observing a
// completed sequence acquires all effects through that sequence.
class StreamEventBackend {
public:
    virtual ~StreamEventBackend() = default;

    // A rejected job returns an invalid fence and must never execute.
    [[nodiscard]] virtual Fence try_submit(Stream stream, Job job) noexcept = 0;
    [[nodiscard]] virtual std::uint64_t completed(Stream stream) const noexcept = 0;
    virtual bool wait(Fence fence) noexcept = 0;

    [[nodiscard]] bool signaled(Fence fence) const noexcept {
        return fence && completed(fence.stream) >= fence.sequence;
    }
};

} // namespace draft_promo
