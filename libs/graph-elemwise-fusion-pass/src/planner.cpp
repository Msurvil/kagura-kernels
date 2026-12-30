#include <gef/planner.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace gef {
namespace {

using Ids = std::vector<Id>;

struct Adjacency {
    Ids start, arcs;

    Adjacency(std::size_t n, std::size_t m) : start(n + 1), arcs(m) {}

    std::span<const Id> operator[](Id v) const noexcept {
        return std::span<const Id>(arcs).subspan(start[v], start[v + 1] - start[v]);
    }
};

struct Vertex {
    Id next = none;    // Next member of the same fusion group.
    Id child = none;   // Most recent elementwise child in the dominator tree.
    Id sibling = none;
};

// A group's permanent identity is its first member. Its schedule rank can change.
struct Group {
    Id rank = 0;
    Id last = none;
    Id size = 1;
    Id direct = none;  // Last vertex for which this group was a direct producer.
    Id tried = none;
    bool marked = false;
};

} // namespace

struct Planner::Workspace {
    Adjacency in, out;
    std::vector<Vertex> vertices;
    std::vector<Group> groups;
    Ids topo, scratch, schedule, group_of, order, offsets, idom, ipdom, last_use;

    Workspace(std::size_t n, std::size_t m)
        : in(n, m), out(n, m), vertices(n), groups(n), topo(n), scratch(n),
          schedule(n), group_of(n), order(n), offsets(n + 1), idom(n), ipdom(n), last_use(n) {}

    Status prepare(std::span<const Node> nodes, std::span<const Edge> edges) noexcept {
        const auto n = static_cast<Id>(nodes.size());
        std::fill_n(in.start.begin(), n + 1, 0);
        std::fill_n(out.start.begin(), n + 1, 0);
        for (const Node& node : nodes) {
            if (node.kind != Kind::input && node.kind != Kind::elementwise &&
                node.kind != Kind::barrier) return Status::invalid_node;
        }
        for (auto [u, v] : edges) {
            if (u >= n || v >= n || nodes[v].kind == Kind::input) return Status::invalid_edge;
            ++in.start[v + 1];
            ++out.start[u + 1];
        }
        for (Id v = 0; v < n; ++v) {
            in.start[v + 1] += in.start[v];
            out.start[v + 1] += out.start[v];
        }

        // Scatter twice by ascending vertex ID to order both adjacency lists.
        std::copy_n(in.start.begin(), n, scratch.begin());
        for (auto [u, v] : edges) in.arcs[scratch[v]++] = u;
        std::copy_n(out.start.begin(), n, scratch.begin());
        for (Id v = 0; v < n; ++v)
            for (Id u : in[v]) out.arcs[scratch[u]++] = v;
        std::copy_n(in.start.begin(), n, scratch.begin());
        for (Id u = 0; u < n; ++u)
            for (Id v : out[u]) in.arcs[scratch[v]++] = u;

        Id end = 0;
        for (Id v = 0; v < n; ++v) {
            scratch[v] = in.start[v + 1] - in.start[v];
            if (!scratch[v]) topo[end++] = v;
        }
        for (Id i = 0; i < end; ++i)
            for (Id v : out[topo[i]])
                if (--scratch[v] == 0) topo[end++] = v;
        return end == n ? Status::ok : Status::cycle;
    }

    // In a DAG all predecessors already have tree parents. Their lowest common
    // ancestor is the new parent. The virtual root also joins disconnected trees.
    void dominators(Id n, bool reverse) noexcept {
        const auto& adj = reverse ? out : in;
        auto& parent = reverse ? ipdom : idom;
        auto& depth = scratch;
        for (Id i = 0; i < n; ++i) {
            const Id v = topo[reverse ? n - 1 - i : i];
            const auto preds = adj[v];
            Id a = preds.empty() ? none : preds.front();
            for (Id j = 1; j < preds.size() && a != none; ++j) {
                Id b = preds[j];
                while (a != b && a != none && b != none) {
                    if (depth[a] >= depth[b]) a = parent[a];
                    else b = parent[b];
                }
                if (b == none) a = none;
            }
            parent[v] = a;
            depth[v] = a == none ? 1 : depth[a] + 1;
        }
    }

    // A rejected target reaches another producer of v. Every group upstream
    // of that target does too. Skip those groups on later probes for v.
    void reject_upstream(Id v, Id target) noexcept {
        Id end = 1;
        scratch[0] = target;
        for (Id i = 0; i < end; ++i) {
            for (Id u = scratch[i]; u != none; u = vertices[u].next) {
                for (Id p : in[u]) {
                    const Id g = group_of[p];
                    if (groups[g].tried != v) {
                        groups[g].tried = v;
                        scratch[end++] = g;
                    }
                }
            }
        }
    }

    // Appending v to target adds edges from its other producers to target.
    // Walk backwards from those producers, stopping at target's current rank.
    // Reaching target would close a cycle, even through previously fused groups.
    bool make_room(Id v, Id target) noexcept {
        const Id first = groups[target].rank;
        Id last = first;
        Id used = 0;
        auto enqueue = [&](Id g) {
            Group& group = groups[g];
            if (group.rank > first && !group.marked) {
                group.marked = true;
                scratch[used++] = g;
                last = (std::max)(last, group.rank);
            }
        };
        for (Id p : in[v]) enqueue(group_of[p]);
        if (!used) return true;

        for (Id i = 0; i < used; ++i) {
            for (Id u = scratch[i]; u != none; u = vertices[u].next) {
                for (Id p : in[u]) {
                    const Id g = group_of[p];
                    if (g == target) {
                        for (Id j = 0; j < used; ++j) groups[scratch[j]].marked = false;
                        return false;
                    }
                    enqueue(g);
                }
            }
        }

        // Marked groups and their dependencies must run before target. Preserve
        // relative order on both sides so all old edges still point forward.
        Id write = first;
        Id saved = 0;
        for (Id i = first; i <= last; ++i) {
            const Id g = schedule[i];
            if (groups[g].marked) {
                groups[g].marked = false;
                schedule[write++] = g;
            } else {
                scratch[saved++] = g;
            }
        }
        for (Id i = 0; i < saved; ++i) schedule[write++] = scratch[i];
        for (Id i = first; i <= last; ++i) groups[schedule[i]].rank = i;
        return true;
    }

    Id choose(Id v, std::span<const Node> nodes, Options options) noexcept {
        const Id root = idom[v];
        bool cycle_seen = false;
        auto accept = [&](Id g) {
            Group& group = groups[g];
            if (group.tried == v) return false;
            group.tried = v;
            if (nodes[g].kind != Kind::elementwise || nodes[g].domain != nodes[v].domain ||
                group.size >= options.max_group_size) return false;
            if (make_room(v, g)) return true;
            // A single conflict is common. Pay for pruning ancestors only
            // once repeated conflicts suggest a long list of candidates.
            if (cycle_seen) reject_upstream(v, g);
            cycle_seen = true;
            return false;
        };

        for (Id p : in[v]) groups[group_of[p]].direct = v;
        if (options.vertical) {
            // Prefer closing a dominated region, then a producer whose paths
            // all reconverge here, then any remaining direct producer.
            if (root != none) {
                const Id g = group_of[root];
                if (groups[g].direct == v && accept(g)) return g;
            }
            for (Id p : in[v])
                if (ipdom[p] == v && accept(group_of[p])) return group_of[p];
            for (Id p : in[v])
                if (accept(group_of[p])) return group_of[p];
        }
        if (!options.horizontal) return none;
        if (root != none) {
            for (Id u = vertices[root].child; u != none; u = vertices[u].sibling) {
                const Id g = group_of[u];
                if (groups[g].direct != v && accept(g)) return g;
            }
        } else {
            // Multi-input joins may share only the virtual dominator. Require
            // a shared operand in that case so unrelated trees stay separate.
            Id previous = none;
            for (Id p : in[v]) {
                if (p == previous) continue;
                previous = p;
                for (Id u : out[p]) {
                    const Id g = group_of[u];
                    if (g != none && idom[u] == none && groups[g].direct != v && accept(g))
                        return g;
                }
            }
        }
        return none;
    }

    Plan fuse(std::span<const Node> nodes, Options options) noexcept {
        const auto n = static_cast<Id>(nodes.size());
        Id count = 0;
        std::fill_n(group_of.begin(), n, none);
        Plan plan{Status::ok};
        for (Id i = 0; i < n; ++i) {
            const Id v = topo[i];
            vertices[v] = {};
            Id g = none;
            if (nodes[v].kind == Kind::elementwise && options.max_group_size > 1) {
                g = choose(v, nodes, options);
                if (options.horizontal && idom[v] != none) {
                    auto& head = vertices[idom[v]].child;
                    vertices[v].sibling = head;
                    head = v;
                }
            }
            if (g == none) {
                g = v;
                groups[g] = Group{count, v};
                schedule[count++] = g;
            } else {
                Group& group = groups[g];
                if (group.direct == v) ++plan.vertical_merges;
                else ++plan.horizontal_merges;
                vertices[group.last].next = v;
                group.last = v;
                ++group.size;
            }
            group_of[v] = g;
        }

        Id end = 0;
        for (Id i = 0; i < count; ++i) {
            offsets[i] = end;
            for (Id v = schedule[i]; v != none; v = vertices[v].next) {
                order[end++] = v;
                group_of[v] = i;
            }
        }
        offsets[count] = end;
        for (Id v = 0; v < n; ++v) {
            Id last = group_of[v];
            for (Id u : out[v]) last = (std::max)(last, group_of[u]);
            if (nodes[v].output || out[v].empty()) last = count;
            last_use[v] = last == group_of[v] ? none : last;
        }
        plan.group_of = {group_of.data(), n};
        plan.order = {order.data(), n};
        plan.offsets = {offsets.data(), count + 1};
        plan.idom = {idom.data(), n};
        plan.ipdom = {ipdom.data(), n};
        plan.last_use = {last_use.data(), n};
        return plan;
    }
};

Planner::Planner(std::size_t max_nodes, std::size_t max_edges) {
    if (max_nodes >= none || max_edges >= none) throw std::length_error("graph capacity");
    workspace_ = std::make_unique<Workspace>(max_nodes, max_edges);
}

Planner::~Planner() = default;

Plan Planner::plan(std::span<const Node> nodes, std::span<const Edge> edges,
                   Options options) noexcept {
    auto& w = *workspace_;
    if (nodes.size() > w.vertices.size() || edges.size() > w.in.arcs.size())
        return {Status::capacity_exceeded};
    if (!options.max_group_size) return {Status::invalid_options};
    const Status status = w.prepare(nodes, edges);
    if (status != Status::ok) return {status};
    const auto n = static_cast<Id>(nodes.size());
    w.dominators(n, false);
    w.dominators(n, true);
    return w.fuse(nodes, options);
}

} // namespace gef
