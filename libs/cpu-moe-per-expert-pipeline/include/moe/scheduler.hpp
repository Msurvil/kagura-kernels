#pragma once

#include <cstdint>
#include <limits>
#include <memory>

namespace moe {

inline constexpr std::uint32_t max_experts = 16;
inline constexpr std::uint32_t max_tokens = 8;
inline constexpr std::uint32_t max_workers = 256;
// A cursor may overshoot by one failed ticket per worker.
inline constexpr std::uint32_t max_tiles =
    ((std::numeric_limits<std::uint32_t>::max)() - max_workers) / max_experts;

struct Batch {
    std::uint32_t experts;
    std::uint32_t tokens;
    std::uint32_t p1_tiles; // per expert
    std::uint32_t p2_tiles; // per expert

    void validate() const;
};

struct Tile {
    std::uint32_t expert;
    std::uint32_t index;
    std::uint32_t tokens;
    std::uint32_t worker;
};

using Kernel = void (*)(void* context, Tile tile) noexcept;

struct Work {
    Batch batch;
    void* context;
    Kernel phase1;
    Kernel phase2;
};

enum class Schedule { two_barrier, per_expert };

struct RoundStats {
    // Summed across workers. Excludes start, final rendezvous and kernel time.
    std::uint64_t dependency_wait_ns;
};

class Pool {
public:
    explicit Pool(std::uint32_t workers);
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    std::uint32_t workers() const noexcept;

    // Synchronous, one submission at a time. Callbacks and their storage must
    // remain valid through return. Pass stats only for instrumented rounds.
    void run(Work work, Schedule schedule = Schedule::per_expert, RoundStats* stats = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace moe
