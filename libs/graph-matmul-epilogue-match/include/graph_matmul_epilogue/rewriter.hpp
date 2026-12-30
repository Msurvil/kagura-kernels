#pragma once

#include "graph_matmul_epilogue/matcher.hpp"

namespace graph_matmul_epilogue {

struct RewriteResult {
    bool changed = false;
    NodeId fused_node = invalid_node;
    Match match{};
};

class EpilogueRewriter final {
public:
    [[nodiscard]] bool fuse(Graph& graph, NodeId output, RewriteResult& result) const noexcept;

private:
    PatternMatcher matcher_{};
};

}  // namespace graph_matmul_epilogue
