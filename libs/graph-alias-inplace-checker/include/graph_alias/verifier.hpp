#pragma once

#include <graph_alias/graph.hpp>

#include <algorithm>
#include <string_view>

namespace graph_alias {

enum class Reason {
    safe,
    invalid_op,
    invalid_slot,
    undeclared,
    same_storage,
    protected_input,
    fixed_output,
    empty,
    size_mismatch,
    partial_output,
    misaligned,
    earlier_output_use,
    conflicting_operand,
    lost_input,
    lost_output,
    simultaneous_access
};

[[nodiscard]] std::string_view describe(Reason reason) noexcept;

struct Verdict {
    Reason reason;
    // For access conflicts, op_count() denotes a final observation.
    Op witness{};
    // For lifetime conflicts, offset from the start of the proposed mapping.
    std::uint64_t byte = 0;
    [[nodiscard]] bool safe() const noexcept { return reason == Reason::safe; }
};

// The intersection with a declared access, relative to the queried view.
struct AliasUse {
    Op op;
    View view;
    Mode mode;
    std::uint64_t offset;
    std::uint64_t bytes;
    bool operator==(const AliasUse&) const = default;
};

// An immutable, indexed snapshot. Each check considers one independent rewrite.
class Verifier {
public:
    explicit Verifier(Graph graph);
    [[nodiscard]] const Graph& graph() const noexcept { return graph_; }
    [[nodiscard]] Verdict check(Op op, Reuse pair) const noexcept;

    // Visits in schedule and slot order. Observations use op_count() as their step.
    template<class Visitor>
    void for_each_use(View view, Visitor&& visit) const {
        const Region r = graph_.region(view);
        for (const auto& e : histories_[r.storage]) {
            const auto first = (std::max)(r.offset, e.begin);
            const auto last = (std::min)(r.offset + r.bytes, e.end);
            if (first < last) {
                visit(AliasUse{Op{e.step}, e.view, e.mode, first - r.offset, last - first});
            }
        }
    }

private:
    struct Event {
        std::size_t step;
        std::uint64_t begin;
        std::uint64_t end;
        View view;
        Mode mode;
    };
    using History = std::vector<Event>;
    Graph graph_;
    std::vector<History> histories_;

    [[nodiscard]] Verdict check_lifetime(Op op, Region input, Region output) const noexcept;
};

} // namespace graph_alias
