#include "graph_matmul_epilogue/rewriter.hpp"

namespace graph_matmul_epilogue {

bool EpilogueRewriter::fuse(Graph& graph, NodeId output, RewriteResult& result) const noexcept {
    result = RewriteResult{};
    Match match{};
    if (!matcher_.try_match(graph, output, match) || !match.has_epilogue()) {
        return false;
    }
    if (match.bias_add != invalid_node && graph.use_count(match.bias_add) > 1U) {
        return false;
    }
    if (match.activation != invalid_node && graph.use_count(match.activation) > 1U) {
        return false;
    }
    if (match.residual_add != invalid_node && graph.use_count(match.residual_add) > 1U) {
        return false;
    }
    if (match.cast != invalid_node && graph.use_count(match.cast) > 1U) {
        return false;
    }
    if (match.matmul != match.output && graph.use_count(match.matmul) > 1U) {
        return false;
    }
    if (!graph.replace_with_fused(match)) {
        return false;
    }
    result.changed = true;
    result.fused_node = output;
    result.match = match;
    return true;
}

}  // namespace graph_matmul_epilogue
