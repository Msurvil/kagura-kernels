#include "check.hpp"

#include <limits>

int main() {
    constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();
    constexpr auto alignment = std::uint64_t{1} << 63;
    ga::Graph graph;
    const auto a = graph.add_buffer(limit, alignment);
    const auto b = graph.add_buffer(limit, alignment);
    CHECK_THROWS(std::out_of_range, graph.slice(a, limit, 1));
    CHECK_THROWS(std::out_of_range, graph.slice(a, 1, limit));
    const auto end = graph.slice(a, limit, 0);
    CHECK(graph.region(end).offset == limit && !graph.overlaps(a, end));
    const auto final_byte = graph.slice(graph.slice(a, limit - 2, 2), 1, 1);
    CHECK(graph.overlaps(a, final_byte));
    using enum ga::Mode;
    const auto op = graph.add_op({{a, read}, {b, write}}, {{0, 1}});
    graph.add_op({{graph.slice(a, 0, limit - 1), write}});
    graph.observe(a);
    const auto result = ga::Verifier(graph).check(op, {0, 1});
    CHECK(result.reason == ga::Reason::lost_input && result.byte == limit - 1);
    graph.add_op({{final_byte, write}});
    CHECK(ga::Verifier(graph).check(op, {0, 1}).safe());

    ga::Graph shifted;
    const auto big = shifted.add_buffer(limit, alignment);
    const auto x = shifted.slice(big, alignment, limit - alignment);
    const auto y = shifted.add_buffer(limit - alignment, alignment);
    const auto next = shifted.add_op({{x, read}, {y, write}}, {{0, 1}});
    shifted.add_op({{shifted.slice(big, limit - 1, 1), read}});
    CHECK(ga::Verifier(shifted).check(next, {0, 1}).byte == limit - alignment - 1);
    return 0;
}
