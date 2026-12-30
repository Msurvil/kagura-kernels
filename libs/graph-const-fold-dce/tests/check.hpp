#pragma once

#include "gcfd/optimize.hpp"

#include <bit>
#include <cstdio>
#include <cstdlib>

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "%s:%d check failed - %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    std::abort(); \
} } while (false)

namespace test {

inline gcfd::Result run(gcfd::Graph& graph) {
    std::vector<gcfd::Scratch> work(graph.nodes.size());
    const auto result = gcfd::optimize(graph, work);
    CHECK(result.error == gcfd::Error::ok);
    return result;
}

inline const gcfd::Node& output(const gcfd::Graph& g, std::size_t i = 0) {
    return g.nodes.at(g.outputs.at(i));
}

inline bool same(const gcfd::Graph& x, const gcfd::Graph& y) {
    if (x.nodes.size() != y.nodes.size() || x.outputs != y.outputs) return false;
    for (std::size_t i = 0; i < x.nodes.size(); ++i) {
        const auto& a = x.nodes[i];
        const auto& b = y.nodes[i];
        if (a.op != b.op || a.inputs != b.inputs || a.integer != b.integer ||
            std::bit_cast<std::uint64_t>(a.real) != std::bit_cast<std::uint64_t>(b.real) ||
            a.extents.rank != b.extents.rank || a.extents.dims != b.extents.dims) return false;
    }
    return true;
}

} // namespace test
