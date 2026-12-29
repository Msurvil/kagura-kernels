#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace grad_ckpt {

using Bytes = std::uint64_t;
using Nanoseconds = std::uint64_t;
inline constexpr Bytes GiB = Bytes{1} << 30;

struct Layer {
    Nanoseconds c_fwd_ns{};
    Nanoseconds c_bwd_ns{};
    Bytes m_act{};
    Bytes m_ckpt{};
    // Measured one-way duration. Zero derives the duration from the link rate.
    Nanoseconds t_offload_ns{};
};

struct Problem {
    std::span<const Layer> layers;
    Bytes vram_budget{24 * GiB};
    Bytes fixed_gpu_bytes{};
    std::uint64_t pcie_gbps{24}; // Decimal GB/s, equivalently bytes/ns.
};

enum class Action : std::uint8_t { KeepInVram, OffloadToHost, Recompute };

enum class Status {
    ok,
    infeasible,
    invalid_input,
    overflow,
    workspace_exhausted,
    output_too_short
};

struct Metrics {
    Bytes peak_gpu_bytes{};
    Nanoseconds compute_ns{}; // Original forward and backward work.
    Nanoseconds recompute_ns{};
    Nanoseconds exposed_transfer_ns{};
    Nanoseconds step_ns{};

    [[nodiscard]] double recomputation_overhead_percent() const noexcept {
        return compute_ns == 0 ? 0.0
            : 100.0 * static_cast<double>(recompute_ns) / static_cast<double>(compute_ns);
    }

    bool operator==(const Metrics&) const = default;
};

struct Result {
    Status status{};
    Metrics metrics{}; // Valid on success.
    [[nodiscard]] explicit operator bool() const noexcept { return status == Status::ok; }
};

// The action span must contain exactly one entry per layer.
[[nodiscard]] Result simulate(const Problem&, std::span<const Action>) noexcept;
[[nodiscard]] Result solve_full(const Problem&, std::span<Action>) noexcept;
[[nodiscard]] Result solve_uniform(const Problem&, std::size_t k, std::span<Action>) noexcept;

// Reuse one workspace per concurrent solve. The bound counts all retained
// states across the layers, including the root and traceback information.
class Workspace {
public:
    explicit Workspace(std::size_t max_states);
    [[nodiscard]] std::size_t states_used() const noexcept { return used_; }

private:
    struct State {
        Bytes resident;
        Nanoseconds elapsed;
        std::size_t parent;
        Action action;
    };
    std::vector<State> states_;
    std::size_t used_{};

    friend Result solve_exact(const Problem&, std::span<Action>, Workspace&) noexcept;
};

// The bounded overload never allocates. The convenience overload grows storage
// as needed. Neither overload rounds memory sizes or drops undominated plans.
[[nodiscard]] Result solve_exact(const Problem&, std::span<Action>, Workspace&) noexcept;
[[nodiscard]] Result solve_exact(const Problem&, std::span<Action>);

} // namespace grad_ckpt
