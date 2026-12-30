#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

namespace gsi {

using NodeId = std::uint32_t;
inline constexpr std::uint32_t any_type = UINT32_MAX;

struct Node {
    std::uint32_t op;
    std::uint32_t dtype;
    auto operator<=>(const Node&) const = default;
};

struct Edge {
    NodeId from;
    NodeId to;
    std::uint32_t port = 0;
};

struct Arc {
    NodeId neighbor;
    std::uint32_t port;
    auto operator<=>(const Arc&) const = default;
};

// Node IDs are positions in the input. Both adjacency lists retain duplicates.
class Graph {
public:
    explicit Graph(std::span<const Node> nodes, std::span<const Edge> edges = {});
    Graph(std::initializer_list<Node> nodes, std::initializer_list<Edge> edges = {})
        : Graph(std::span<const Node>(nodes), std::span<const Edge>(edges)) {}

    std::size_t size() const noexcept { return nodes_.size(); }
    std::size_t edge_count() const noexcept { return outputs_.arcs.size(); }
    Node node(NodeId id) const { return nodes_.at(id); }
    std::span<const Arc> inputs(NodeId id) const { return inputs_.at(id); }
    std::span<const Arc> outputs(NodeId id) const { return outputs_.at(id); }

private:
    friend class Matcher;
    struct Adjacency {
        std::vector<std::size_t> offsets;
        std::vector<Arc> arcs;
        std::span<const Arc> at(NodeId id) const;
    };

    std::vector<Node> nodes_;
    Adjacency inputs_, outputs_;
    std::vector<NodeId> by_type_;
    bool has_wildcards_ = false;

    std::span<const NodeId> candidates(Node type) const;
};

} // namespace gsi
