#pragma once

#include "graph_matmul_epilogue/ir.hpp"

namespace graph_matmul_epilogue {

class PatternMatcher final {
public:
    // Walks from output to MatMul. The caller owns the result storage.
    [[nodiscard]] bool try_match(const Graph& graph, NodeId output, Match& result) const noexcept;

    [[nodiscard]] bool is_match(const Graph& graph, NodeId output) const noexcept;
};

}  // namespace graph_matmul_epilogue
