#include "gcfd/optimize.hpp"

namespace gcfd {

Result optimize(Graph& graph, std::span<Scratch> work) noexcept {
    GraphView view{graph.nodes, graph.outputs};
    const Result result = gcfd::optimize(view, work);
    if (result.removed != 0) {
        using Offset = std::vector<Node>::difference_type;
        graph.nodes.erase(graph.nodes.begin() + static_cast<Offset>(view.nodes.size()),
                          graph.nodes.end());
    }
    return result;
}

} // namespace gcfd
