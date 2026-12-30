#pragma once

#include <gef/planner.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s(%d) check failed  %s\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

namespace test {

inline constexpr gef::Node input{gef::Kind::input};
inline constexpr gef::Node op{};
inline constexpr gef::Node barrier{gef::Kind::barrier};

inline bool matches(std::span<const gef::Id> actual, std::initializer_list<gef::Id> expected) {
    return std::ranges::equal(actual, expected);
}

inline void verify(const gef::Plan& plan, std::span<const gef::Node> nodes,
                   std::span<const gef::Edge> edges, gef::Options options = {}) {
    CHECK(plan.status == gef::Status::ok);
    CHECK(plan.group_of.size() == nodes.size());
    CHECK(plan.order.size() == nodes.size());
    CHECK(plan.last_use.size() == nodes.size());
    CHECK(plan.idom.size() == nodes.size() && plan.ipdom.size() == nodes.size());
    CHECK(!plan.offsets.empty() && plan.offsets.front() == 0);
    CHECK(plan.offsets.back() == nodes.size());
    CHECK(plan.group_count() + plan.vertical_merges + plan.horizontal_merges == nodes.size());
    CHECK(options.vertical || !plan.vertical_merges);
    CHECK(options.horizontal || !plan.horizontal_merges);
    std::vector<gef::Id> position(nodes.size(), gef::none);
    gef::Id index = 0;
    for (gef::Id g = 0; g < plan.group_count(); ++g) {
        CHECK(plan.offsets[g] < plan.offsets[g + 1] && plan.offsets[g + 1] <= nodes.size());
        const auto members = plan.members(g);
        CHECK(members.size() <= options.max_group_size);
        for (auto v : members) {
            CHECK(v < nodes.size() && position[v] == gef::none);
            position[v] = index++;
            CHECK(plan.group_of[v] == g);
            CHECK(nodes[v].domain == nodes[members.front()].domain);
            CHECK(nodes[v].kind == gef::Kind::elementwise || members.size() == 1);
        }
    }
    std::vector<gef::Id> last(nodes.size(), gef::none);
    for (auto [u, v] : edges) {
        CHECK(position[u] < position[v]);
        CHECK(plan.group_of[u] <= plan.group_of[v]);
        if (last[u] == gef::none || last[u] < plan.group_of[v]) last[u] = plan.group_of[v];
    }
    for (gef::Id v = 0; v < nodes.size(); ++v) {
        if (last[v] == gef::none || nodes[v].output) last[v] = plan.group_count();
        else if (last[v] == plan.group_of[v]) last[v] = gef::none;
        CHECK(last[v] == plan.last_use[v]);
    }
}

} // namespace test
