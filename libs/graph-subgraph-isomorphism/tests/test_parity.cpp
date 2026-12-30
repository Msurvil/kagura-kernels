#include "check.hpp"

#include <algorithm>
#include <random>
#include <vector>

namespace test {

using Image = std::vector<gsi::NodeId>;

struct Data {
    std::vector<gsi::Node> nodes;
    std::vector<gsi::Edge> edges;

    auto uses(gsi::NodeId from) const {
        return std::ranges::count_if(edges, [=](auto e) { return e.from == from; });
    }
    auto copies(gsi::NodeId from, gsi::NodeId to, unsigned port) const {
        return std::ranges::count_if(edges, [=](auto e) {
            return e.from == from && e.to == to && e.port == port;
        });
    }
};

// Independent oracle over the original edge lists. Check complete injections
// in ID order without using any graph index or partial edge pruning.
bool accepts(const Data& host, const Data& pattern, const Image& ids, gsi::Options opts) {
    if (opts.anchor && ids[opts.anchor->pattern] != opts.anchor->host) {
        return false;
    }
    for (gsi::NodeId p = 0; p < ids.size(); ++p) {
        const auto need = pattern.nodes[p];
        const auto got = host.nodes[ids[p]];
        if ((need.op != gsi::any_type && need.op != got.op) ||
            (need.dtype != gsi::any_type && need.dtype != got.dtype)) {
            return false;
        }
        if (opts.closed_intermediates && pattern.uses(p) && pattern.uses(p) != host.uses(ids[p])) {
            return false;
        }
        for (gsi::NodeId q = 0; q < ids.size(); ++q) {
            for (unsigned port = 0; port < 3; ++port) {
                const auto want = pattern.copies(p, q, port);
                const auto have = host.copies(ids[p], ids[q], port);
                if (opts.induced ? have != want : have < want) {
                    return false;
                }
            }
        }
    }
    return true;
}

void compare(const Data& h, const Data& p, gsi::Matcher& matcher, gsi::Options opts) {
    std::vector<Image> expected, actual;
    Image ids;
    auto enumerate = [&](auto& self) -> void {
        if (ids.size() == p.nodes.size()) {
            if (test::accepts(h, p, ids, opts)) {
                expected.push_back(ids);
            }
            return;
        }
        for (gsi::NodeId id = 0; id < h.nodes.size(); ++id) {
            if (std::ranges::find(ids, id) == ids.end()) {
                ids.push_back(id);
                self(self);
                ids.pop_back();
            }
        }
    };
    enumerate(enumerate);
    auto collect = [&](gsi::Mapping mapping) {
        actual.emplace_back(mapping.begin(), mapping.end());
        return true;
    };
    const gsi::Graph host(h.nodes, h.edges), pattern(p.nodes, p.edges);
    CHECK(matcher.for_each(host, pattern, collect, opts) == expected.size());
    std::ranges::sort(actual);
    CHECK(actual == expected);
}

} // namespace test

int main() {
    std::mt19937 random(0x86a5u);
    auto draw = [&](unsigned n) { return static_cast<unsigned>(random() % n); };
    gsi::Matcher matcher(6, 4);
    for (unsigned trial = 0; trial < 500; ++trial) {
        test::Data host, pattern;
        const auto n = 1 + draw(6);
        const auto k = draw(5);
        for (unsigned i = 0; i < n; ++i) {
            host.nodes.push_back({draw(3), draw(2)});
        }
        const auto edges = draw(3 * n + 1);
        for (unsigned i = 0; i < edges; ++i) {
            const gsi::Edge e{draw(n), draw(n), draw(3)};
            host.edges.push_back(e);
            if (e.from < k && e.to < k && (trial % 2 || draw(2))) {
                pattern.edges.push_back(e);
            }
        }
        for (unsigned i = 0; i < k; ++i) {
            auto node = host.nodes[i % n];
            if (draw(2)) {
                node.op = gsi::any_type;
            }
            if (draw(2)) {
                node.dtype = gsi::any_type;
            }
            pattern.nodes.push_back(node);
        }
        if (k && trial % 3 == 0) {
            pattern.edges.push_back({draw(k), draw(k), draw(3)});
        }
        for (unsigned mode = 0; mode < 4; ++mode) {
            gsi::Options opts{.induced = bool(mode & 1), .closed_intermediates = bool(mode & 2)};
            test::compare(host, pattern, matcher, opts);
            if (k) {
                opts.anchor = gsi::Anchor{draw(k), draw(n)};
                test::compare(host, pattern, matcher, opts);
            }
        }
    }
    return 0;
}
