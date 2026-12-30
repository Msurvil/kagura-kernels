#include "check.hpp"

#include <stdexcept>
#include <vector>

int main() {
    constexpr gsi::Node x{1, 32};
    const gsi::Graph host({x, x, x, x}, {{0, 2}, {0, 1}, {2, 3}, {1, 3}});
    const gsi::Graph reordered({x, x, x, x}, {{1, 3}, {0, 1}, {2, 3}, {0, 2}});
    const gsi::Graph query({x, x}, {{0, 1}});
    gsi::Matcher matcher(4, 2);
    std::vector<gsi::NodeId> seen;
    auto record = [&](gsi::Mapping ids) {
        seen.push_back(10 * ids[0] + ids[1]);
        return true;
    };
    CHECK(matcher.for_each(host, query, record, {.limit = 0}) == 0);
    CHECK(seen.empty());
    CHECK(matcher.for_each(host, query, record, {.limit = 2}) == 2);
    CHECK((seen == std::vector<gsi::NodeId>{1, 2}));
    seen.clear();
    CHECK(matcher.for_each(host, query, record) == 4);
    const auto expected = seen;
    CHECK((expected == std::vector<gsi::NodeId>{1, 2, 13, 23}));
    seen.clear();
    CHECK(matcher.for_each(reordered, query, record) == 4);
    CHECK(seen == expected);

    auto stop = [&](gsi::Mapping) {
        CHECK(test::throws<std::logic_error>([&] { matcher.count(host, query); }));
        return false;
    };
    CHECK(matcher.for_each(host, query, stop) == 1);
    struct Interrupted {};
    CHECK(test::throws<Interrupted>([&] {
        matcher.for_each(host, query, [](gsi::Mapping) -> bool { throw Interrupted{}; });
    }));
    CHECK(matcher.count(host, query) == 4);
    return 0;
}
