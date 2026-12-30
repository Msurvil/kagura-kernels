#include <gsi/matcher.hpp>

#include <algorithm>
#include <stdexcept>

namespace gsi {

Matcher::Matcher(std::size_t host_capacity, std::size_t pattern_capacity) {
    if (host_capacity >= UINT32_MAX || pattern_capacity >= UINT32_MAX) {
        throw std::length_error("capacity outside node ID range");
    }
    reverse_.assign(host_capacity, unbound);
    mapping_.assign(pattern_capacity, unbound);
    ranks_.resize(pattern_capacity);
    frames_.resize(pattern_capacity);
}

Matcher::Search::Search(Matcher& matcher, const Graph& graph, const Graph& query, Options opts)
    : work(matcher), host(graph), pattern(query), options(opts) {
    if (work.active_) {
        throw std::logic_error("matcher already in use");
    }
    if (host.size() > work.reverse_.size() || pattern.size() > work.mapping_.size()) {
        throw std::length_error("matcher capacity exceeded");
    }
    if (host.has_wildcards_) {
        throw std::invalid_argument("wildcards require a pattern");
    }
    if (options.anchor && (options.anchor->pattern >= pattern.size() ||
                           options.anchor->host >= host.size())) {
        throw std::out_of_range("invalid anchor");
    }
    work.active_ = true;
}

Matcher::Search::~Search() {
    // Also unwind early termination and exceptions from the visitor.
    while (depth != 0) {
        pop();
    }
    work.active_ = false;
}

void Matcher::Search::pop() {
    const auto p = work.frames_[--depth].node;
    work.reverse_[work.mapping_[p]] = unbound;
    work.mapping_[p] = unbound;
}

bool Matcher::Search::plan() {
    if (pattern.size() > host.size() || pattern.edge_count() > host.edge_count()) {
        return false;
    }
    auto& ranks = work.ranks_;
    for (NodeId p = 0; p < pattern.size(); ++p) {
        auto pool = host.candidates(pattern.node(p));
        if (pool.empty()) {
            return false;
        }
        ranks[p] = {pool, pattern.inputs(p).size() + pattern.outputs(p).size(), 0, false};
    }

    // Frontier membership depends only on the prefix of the pattern order.
    // Prefer more links to that prefix, then rarer types and higher degree.
    auto better = [](const Rank& a, const Rank& b) {
        if (a.links != b.links) {
            return a.links > b.links;
        }
        if (a.pool.size() != b.pool.size()) {
            return a.pool.size() < b.pool.size();
        }
        return a.degree > b.degree;
    };
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        NodeId best = unbound;
        if (i == 0 && options.anchor) {
            best = options.anchor->pattern;
            ranks[best].pool = {&options.anchor->host, 1};
        } else {
            for (NodeId p = 0; p < pattern.size(); ++p) {
                if (!ranks[p].selected && (best == unbound || better(ranks[p], ranks[best]))) {
                    best = p;
                }
            }
        }
        ranks[best].selected = true;
        work.frames_[i].node = best;
        for (const auto arc : pattern.inputs(best)) {
            ++ranks[arc.neighbor].links;
        }
        for (const auto arc : pattern.outputs(best)) {
            ++ranks[arc.neighbor].links;
        }
    }
    return true;
}

void Matcher::Search::seed() {
    auto& frame = work.frames_[depth];
    frame.roots = work.ranks_[frame.node].pool;
    frame.neighbors = {};
    auto bound = frame.roots.size();
    // Every solution lies in the intersection. Enumerate the shortest list
    // and test the other constraints on demand.
    auto narrow = [&](std::span<const Arc> arcs, bool incoming) {
        for (const auto arc : arcs) {
            const auto h = work.mapping_[arc.neighbor];
            if (h != unbound) {
                const auto list = incoming ? host.outputs(h) : host.inputs(h);
                if (list.size() < bound) {
                    frame.roots = {};
                    frame.neighbors = list;
                    bound = list.size();
                }
            }
        }
    };
    narrow(pattern.inputs(frame.node), true);
    narrow(pattern.outputs(frame.node), false);
}

NodeId Matcher::Frame::take() {
    if (!roots.empty()) {
        const auto id = roots.front();
        roots = roots.subspan(1);
        return id;
    }
    if (neighbors.empty()) {
        return unbound;
    }
    const auto id = neighbors.front().neighbor;
    do {
        neighbors = neighbors.subspan(1);
    } while (!neighbors.empty() && neighbors.front().neighbor == id);
    return id;
}

bool Matcher::Search::feasible(NodeId p, NodeId h) const {
    if (work.reverse_[h] != unbound) {
        return false;
    }
    const auto type = pattern.node(p);
    const auto actual = host.node(h);
    if ((type.op != any_type && type.op != actual.op) ||
        (type.dtype != any_type && type.dtype != actual.dtype)) {
        return false;
    }

    const auto uses = pattern.outputs(p);
    const auto outputs = host.outputs(h);
    if (options.closed_intermediates && !uses.empty() && uses.size() != outputs.size()) {
        return false;
    }

    auto compatible = [&](std::span<const Arc> need, std::span<const Arc> have) {
        if (need.size() > have.size()) {
            return false;
        }
        std::size_t internal = 0;
        std::size_t pending = 0;
        for (std::size_t i = 0; i < need.size();) {
            const auto arc = need[i];
            const auto target = arc.neighbor == p ? h : work.mapping_[arc.neighbor];
            if (target == unbound) {
                ++pending;
                do {
                    ++i;
                } while (i < need.size() && need[i].neighbor == arc.neighbor);
                continue;
            }

            // A run of identical arcs needs at least as many copies in the host.
            const auto start = i++;
            while (i < need.size() && need[i] == arc) {
                ++i;
            }
            const auto copies = i - start;
            const Arc key{target, arc.port};
            const auto pos = std::ranges::lower_bound(have, key);
            const std::span<const Arc> rest(pos, have.end());
            if (rest.size() < copies || rest[copies - 1] != key) {
                return false;
            }
            internal += copies;
        }

        // Distinct future neighbors need distinct unused IDs. For induced
        // matches, also rule out every extra arc within the partial image.
        std::size_t present = 0;
        NodeId previous = unbound;
        for (const auto arc : have) {
            if (!options.induced && pending == 0) {
                break;
            }
            if (arc.neighbor == h || work.reverse_[arc.neighbor] != unbound) {
                ++present;
            } else if (pending != 0 && arc.neighbor != previous) {
                --pending;
                previous = arc.neighbor;
            }
        }
        return pending == 0 && (!options.induced || present == internal);
    };
    return compatible(pattern.inputs(p), host.inputs(h)) && compatible(uses, outputs);
}

bool Matcher::Search::next() {
    if (first) {
        first = false;
        if (!plan()) {
            return false;
        }
        if (pattern.size() == 0) {
            return true;
        }
        seed();
    } else if (depth == 0) {
        return false;
    } else {
        pop();
    }

    for (;;) {
        auto& frame = work.frames_[depth];
        const auto h = frame.take();
        if (h == unbound) {
            if (depth == 0) {
                return false;
            }
            pop();
        } else if (feasible(frame.node, h)) {
            work.mapping_[frame.node] = h;
            work.reverse_[h] = frame.node;
            if (++depth == pattern.size()) {
                return true;
            }
            seed();
        }
    }
}

} // namespace gsi
