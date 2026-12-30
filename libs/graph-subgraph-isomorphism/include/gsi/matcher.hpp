#pragma once

#include <gsi/graph.hpp>

#include <optional>

namespace gsi {

struct Anchor {
    NodeId pattern;
    NodeId host;
};

struct Options {
    bool induced = false;
    // Every use of a non-sink pattern node must be listed in the pattern.
    bool closed_intermediates = false;
    std::size_t limit = SIZE_MAX;
    // Start at this pair when revisiting a changed operator.
    std::optional<Anchor> anchor = std::nullopt;
};

// Indexed by pattern ID. The view is valid only during the visitor call.
using Mapping = std::span<const NodeId>;

class Matcher {
public:
    Matcher(std::size_t host_capacity, std::size_t pattern_capacity);
    Matcher(const Matcher&) = delete;
    Matcher& operator=(const Matcher&) = delete;

    // Return false from the visitor to stop. The last mapping is counted.
    template<class Visitor>
    std::size_t for_each(const Graph& host, const Graph& pattern, Visitor&& visitor,
                         Options options = {}) {
        Search search(*this, host, pattern, options);
        std::size_t found = 0;
        while (found < options.limit && search.next()) {
            ++found;
            if (!visitor(Mapping(mapping_.data(), pattern.size()))) {
                break;
            }
        }
        return found;
    }

    std::size_t count(const Graph& host, const Graph& pattern, Options options = {}) {
        return for_each(host, pattern, [](Mapping) { return true; }, options);
    }

private:
    static constexpr NodeId unbound = UINT32_MAX;

    struct Rank {
        std::span<const NodeId> pool;
        std::size_t degree, links;
        bool selected;
    };

    struct Frame {
        NodeId node;
        std::span<const NodeId> roots;
        std::span<const Arc> neighbors;
        NodeId take();
    };

    struct Search {
        Matcher& work;
        const Graph& host;
        const Graph& pattern;
        Options options;
        std::size_t depth = 0;
        bool first = true;

        Search(Matcher&, const Graph&, const Graph&, Options);
        ~Search();
        bool next();
        bool plan();
        void seed();
        bool feasible(NodeId p, NodeId h) const;
        void pop();
    };

    std::vector<NodeId> reverse_, mapping_;
    std::vector<Rank> ranks_;
    std::vector<Frame> frames_;
    bool active_ = false;
};

} // namespace gsi
