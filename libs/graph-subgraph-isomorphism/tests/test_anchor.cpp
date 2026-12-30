#include "check.hpp"

#include <stdexcept>

int main() {
    constexpr gsi::Node input{1, 16}, add{2, 16}, act{3, 16};
    const gsi::Graph host({input, input, add, act, add, act},
                          {{0, 2}, {1, 2}, {2, 3}, {1, 4}, {4, 5}});
    const gsi::Graph path({input, add, act}, {{0, 1}, {1, 2}});
    gsi::Matcher matcher(6, 3);
    const gsi::Options pinned{.anchor = gsi::Anchor{1, 2}};
    auto check_ids = [](gsi::Mapping ids) {
        CHECK(ids[0] <= 1 && ids[1] == 2 && ids[2] == 3);
        return true;
    };
    CHECK(matcher.for_each(host, path, check_ids, pinned) == 2);
    CHECK(matcher.count(host, path, {.anchor = gsi::Anchor{2, 5}}) == 1);
    CHECK(matcher.count(host, path, {.anchor = gsi::Anchor{1, 0}}) == 0);
    CHECK(matcher.count(host, path, {.closed_intermediates = true, .anchor = pinned.anchor}) == 1);
    CHECK(test::throws<std::out_of_range>([&] {
        matcher.count(host, path, {.anchor = gsi::Anchor{3, 0}});
    }));
    CHECK(test::throws<std::out_of_range>([&] {
        matcher.count(host, path, {.anchor = gsi::Anchor{0, UINT32_MAX}});
    }));
    CHECK(matcher.count(host, path) == 3);
    return 0;
}
