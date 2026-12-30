#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace remat {

using Id = std::size_t;
using Ids = std::span<const Id>;
using Amount = std::uint64_t;

enum class Kind { input, operation, pinned };

// A single-output forward node. Inputs are earlier node indices, in operand order.
struct Node {
    Ids inputs{};
    Amount bytes{};
    Amount cost{1};
    Kind kind{Kind::operation};
};

struct Backward {
    Ids needs{};
};

struct Graph {
    std::span<const Node> forward;
    std::span<const Backward> backward;  // execution order
};

enum class Code { replay, backward };
enum class Source { forward, replay };

struct Value {
    Source source{};
    Id index{};  // forward node or replay instruction
    bool operator==(const Value&) const = default;
};

struct Instruction {
    Code code{};
    Id original{};  // forward node for replay, backward index otherwise
    std::size_t first_operand{};
    std::size_t operand_count{};
    std::size_t last_use{};  // inclusive instruction index
    bool operator==(const Instruction&) const = default;
};

struct Selection {
    bool feasible{};
    bool optimal{};
    Amount saved_bytes{};
    Amount replay_cost{};
    std::size_t instruction_count{};
    std::size_t operand_count{};
    Ids checkpoints{};  // valid until the next select or planner destruction
};

struct Emission {
    bool written{};
    Amount peak_replay_bytes{};
    bool peak_overflow{};  // peak saturated, program remains valid
};

// Borrows the entire immutable graph, including every operand list.
// Construction validates the IR and allocates all reusable work buffers.
class Planner {
public:
    explicit Planner(Graph graph);
    Planner(const Planner&) = delete;
    Planner& operator=(const Planner&) = delete;

    // The budget covers retained forward activations. Search is exhaustive
    // through exact_limit individually affordable candidates and greedy above it.
    [[nodiscard]] Selection select(Amount budget, std::size_t exact_limit = 16) noexcept;

    // Writes the latest feasible selection. Both buffers are untouched on failure.
    [[nodiscard]] Emission emit(std::span<Instruction> program,
                                std::span<Value> operands) noexcept;

private:
    struct Score {
        Amount cost{};
        std::size_t replays{};
    };

    Graph graph_;
    std::vector<Id> candidates_, checkpoints_, location_;
    std::vector<unsigned char> fixed_, saved_, best_, used_;
    std::vector<Amount> masks_, release_;
    Selection plan_{};

    std::size_t propagate(std::size_t first) noexcept;
    void check_bounds();
    Score evaluate() noexcept;
    void exact(Amount budget, Amount& bytes) noexcept;
    void greedy(Amount budget, Amount& bytes) noexcept;
    void finalize(Amount bytes, bool optimal) noexcept;
};

}  // namespace remat
