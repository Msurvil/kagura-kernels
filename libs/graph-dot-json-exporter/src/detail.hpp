#pragma once

#include "graph_export/exporter.hpp"

namespace graph_export::detail {

struct Memory {
    std::uint64_t total_output_bytes = 0;
    std::uint64_t max_workspace_bytes = 0;
    std::uint64_t arena_extent_bytes = 0;
};

Error inspect(GraphView graph, Memory& memory) noexcept;

} // namespace graph_export::detail
