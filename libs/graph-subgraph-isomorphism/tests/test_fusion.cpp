#include "check.hpp"

#include <array>
#include <vector>

int main() {
    constexpr gsi::Node input{0, 16}, matmul{1, 16}, add{2, 16}, relu{3, 16};
    const gsi::Graph host({input, matmul, add, relu, matmul, add, relu, add},
                          {{0, 1}, {1, 2}, {0, 2, 1}, {2, 3}, {3, 4}, {4, 5},
                           {0, 5, 1}, {5, 6}, {2, 7}, {6, 7, 1}});
    // Pattern IDs deliberately differ from execution order.
    const gsi::Graph pattern({relu, matmul, add}, {{1, 2}, {2, 0}});
    gsi::Matcher matcher(host.size(), pattern.size());
    std::vector<std::array<gsi::NodeId, 3>> matches;
    auto record = [&](gsi::Mapping ids) {
        matches.push_back({ids[0], ids[1], ids[2]});
        return true;
    };
    CHECK(matcher.for_each(host, pattern, record, {.induced = true}) == 2);
    CHECK((matches[0] == std::array<gsi::NodeId, 3>{3, 1, 2}));
    CHECK((matches[1] == std::array<gsi::NodeId, 3>{6, 4, 5}));

    // Node 2 feeds another consumer. Node 6 is an exposed output and can escape.
    matches.clear();
    CHECK(matcher.for_each(host, pattern, record, {.closed_intermediates = true}) == 1);
    CHECK((matches.front() == std::array<gsi::NodeId, 3>{6, 4, 5}));
    return 0;
}
