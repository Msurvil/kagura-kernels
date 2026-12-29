// SPDX-License-Identifier: MIT
#pragma once

#include "subblock/pipeline.hpp"

#include <vector>

namespace subblock {

struct SimConfig {
    std::uint32_t nvme_gbps = 7;     // Decimal GB/s, equivalently bytes/ns.
    std::uint32_t h2d_gbps = 12;
    std::uint32_t read_base_ns = 90'000;
    std::uint32_t read_jitter_ns = 220'000;
    std::uint32_t stall_per_mille = 10;
    std::uint32_t stall_ns = 1'300'000;
    std::uint32_t h2d_setup_ns = 3'000;
};

struct Timing {
    std::uint64_t read_ns;
    std::uint64_t transfer_busy_ns;
    std::uint64_t total_ns;
    double overlap_percent() const noexcept;
};

// A zero-filled device. Requests prepare concurrently, then contend for
// one NVMe link. A separate serial H2D link accepts work at callback time.
class SimulatedEngine final : public ReadEngine {
public:
    explicit SimulatedEngine(std::size_t depth = default_queue_depth, SimConfig config = {});
    void reset(std::uint64_t seed) noexcept; // Between runs only.
    std::optional<Completion> submit(ReadOp op) noexcept override;
    Completion wait() noexcept override;
    void transfer(std::size_t byte_len) noexcept;
    Timing timing() const noexcept;

private:
    struct Pending {
        std::uint64_t ready_ns = 0;
        std::span<std::byte> buffer{};
    };
    std::uint32_t sample() noexcept;
    std::vector<Pending> pending_;
    SimConfig config_;
    std::uint64_t state_ = 0;
    std::uint64_t read_ns_ = 0;
    std::uint64_t transfer_end_ns_ = 0;
    std::uint64_t transfer_busy_ns_ = 0;
};

} // namespace subblock
