// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace mpram {

enum class Format { MXFP4, IQ2_XXS, IQ1_S };
enum class Backend { automatic, scalar, avx2, avx_vnni };

// Wire layouts (little endian). The kernels also accept unaligned byte buffers.
struct MXFP4 {
    std::uint8_t e;
    std::uint8_t qs[16];
};
struct IQ2_XXS {
    std::uint16_t d;
    std::uint16_t qs[32];
};
struct IQ1_S {
    std::uint16_t d;
    std::uint8_t qs[32];
    std::uint16_t qh[8];
};
static_assert(sizeof(MXFP4) == 17 && offsetof(MXFP4, qs) == 1);
static_assert(sizeof(IQ2_XXS) == 66 && offsetof(IQ2_XXS, qs) == 2);
static_assert(sizeof(IQ1_S) == 50 && offsetof(IQ1_S, qh) == 34);

// Returns zero for an invalid width, format, or byte count overflow.
[[nodiscard]] std::size_t row_bytes(Format, std::size_t columns) noexcept;
[[nodiscard]] bool available(Backend) noexcept;
[[nodiscard]] bool has_waitpkg() noexcept;

// One eligible logical processor per physical core.
struct Core {
    unsigned group;  // Windows processor group, zero on Linux
    unsigned cpu;    // Group-relative on Windows
    bool efficiency;
};
[[nodiscard]] std::vector<Core> discover_cores();
[[nodiscard]] std::vector<Core> select_cores(std::span<const Core> cores,
                                             std::size_t reserve_e_cores,
                                             std::size_t limit = 0);

struct Config {
    std::size_t hidden;
    std::size_t intermediate;
    std::size_t max_slots;
    std::size_t max_tokens = 1;
    std::size_t workers = 0; // All selected cores
    std::size_t reserve_e_cores = 0;
    bool pin = true;
    Backend backend = Backend::automatic;
};

struct ExpertSlotView {
    Format format;
    const void* w13; // Gate [I,H], then Up [I,H] unless up is supplied separately
    const void* w2;  // Down [H,I]
    std::size_t token = 0;
    const void* up = nullptr;
};

struct WorkerTiles {
    std::size_t gate_up{}, down{};
};

class Pool {
public:
    explicit Pool(Config);
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] std::size_t workers() const noexcept;
    [[nodiscard]] std::size_t pinned_workers() const noexcept;
    [[nodiscard]] std::size_t parked_workers() const noexcept;
    // Counts from the last successful layer, indexed by worker.
    [[nodiscard]] WorkerTiles worker_tiles(std::size_t worker) const;

    // A synchronous wake barrier. Ending a round requests parking asynchronously.
    void begin_round();
    void end_round() noexcept;
    void park_idle() noexcept;

    // Input [tokens,H], output [slots,H]. All spans and weights are borrowed
    // until return. Invalid shapes/slots return false before writing any output.
    [[nodiscard]] bool run_layer_mixed(std::span<const ExpertSlotView> slots,
                                       std::span<const float> input,
                                       std::span<float> output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mpram
