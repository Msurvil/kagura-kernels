#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace graph_export {

// Text is borrowed UTF-8. Byte counts describe one execution of this node.
struct Node {
    std::string_view name;
    std::string_view op;
    std::uint64_t output_bytes = 0;
    std::uint64_t workspace_bytes = 0;
    std::optional<std::uint64_t> arena_offset_bytes = std::nullopt;
    std::optional<std::uint32_t> fusion_group = std::nullopt;
};

// Endpoints index GraphView::nodes. Ports are opaque operator-local IDs.
struct Edge {
    std::size_t from;
    std::size_t to;
    std::uint32_t from_port = 0;
    std::uint32_t to_port = 0;
};

struct GraphView {
    std::string_view name;
    std::span<const Node> nodes;
    std::span<const Edge> edges;
};

} // namespace graph_export
