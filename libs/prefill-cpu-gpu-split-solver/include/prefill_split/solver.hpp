#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace prefill_split {

inline constexpr std::size_t max_experts = 256;
inline constexpr std::uint32_t max_tokens = 256;
using ExpertId = std::uint32_t;
using Ticks = std::uint64_t;

struct Expert {
    ExpertId id;
    std::uint32_t tokens;
    std::uint64_t weight_bytes;
};

// Decimal GB/s (bytes/ns), TFLOP/s and nanoseconds. The two host clients
// have individual ceilings and also share the aggregate DDR ceiling.
struct Hardware {
    double ddr_gbps = 100.0;
    double cpu_gbps = 80.0;
    double pcie_gbps = 32.0;
    double gpu_gbps = 1200.0;
    double cpu_tflops = 4.0;
    double gpu_tflops = 80.0;
    double bytes_per_weight = 2.0;
    std::uint32_t quantum_ns = 1000;
};

struct Cost {
    Expert expert;
    double cpu_gemm_ns;
    double h2d_ns;
    double gpu_gemm_ns;
    std::uint32_t cpu_ticks;
    std::uint32_t gpu_ticks;
};

enum class Status {
    ok,
    invalid_hardware,
    too_many_experts,
    invalid_expert,
    duplicate_id,
    cost_overflow,
    invalid_partition,
    workspace_exhausted
};

struct Timing {
    Ticks cpu_ticks{}; // Includes any stall during shared reads.
    Ticks gpu_ticks{};
    Ticks stall_ticks{}; // Common extra duration included in both totals.
    Ticks makespan_ticks{};
    std::uint32_t quantum_ns{};

    [[nodiscard]] double makespan_us() const noexcept {
        return static_cast<double>(makespan_ticks) * quantum_ns / 1000.0;
    }
};

struct Plan {
    Status status{};
    Timing timing{};
    std::array<ExpertId, max_experts> ids{};
    std::size_t cpu_count{};
    std::size_t gpu_count{};

    [[nodiscard]] std::span<const ExpertId> cpu_set() const noexcept {
        return {ids.data(), cpu_count};
    }
    [[nodiscard]] std::span<const ExpertId> gpu_set() const noexcept {
        return {ids.data() + cpu_count, gpu_count};
    }
};

namespace detail {
struct State;
}

// Allocates two frontiers once. Use a separate workspace per concurrent solve.
class Workspace {
public:
    explicit Workspace(std::size_t states_per_frontier = 65536);
    ~Workspace();
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t peak_states() const noexcept { return peak_; }

private:
    friend class Layer;
    std::size_t capacity_;
    std::size_t peak_{};
    std::unique_ptr<detail::State[]> states_;
};

// Owns the validated cost table in ascending expert ID order.
class Layer {
public:
    explicit Layer(std::span<const Expert> active_ram, Hardware hardware = {}) noexcept;

    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] std::span<const Cost> costs() const noexcept {
        return {costs_.data(), count_};
    }

    // Unlisted experts run on the GPU. Duplicate or unknown IDs are invalid.
    [[nodiscard]] Plan evaluate(std::span<const ExpertId> cpu_ids) const noexcept;
    [[nodiscard]] Plan threshold(std::uint32_t theta) const noexcept;
    [[nodiscard]] Plan greedy() const noexcept;
    [[nodiscard]] Plan optimal(Workspace& workspace) const noexcept;

private:
    [[nodiscard]] Timing timing(const detail::State& state) const noexcept;
    [[nodiscard]] Plan finish(const detail::State& state) const noexcept;
    [[nodiscard]] detail::State greedy_state() const noexcept;

    Hardware hardware_;
    Status status_ = Status::ok;
    std::array<Cost, max_experts> costs_{};
    std::size_t count_{};
    std::uint64_t total_bytes_{};
    Ticks all_gpu_ticks_{};
};

} // namespace prefill_split
