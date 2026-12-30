#include "support.hpp"

#include <limits>

int main() {
    constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();
    // Reuse, partial overlap, a gap, an unplaced output and an empty range.
    const ge::Node plan[] = {
        {"a", "A", 32, 4, 16}, {"b", "B", 32, 64, 16}, {"c", "C", 32, 8, 32},
        {"d", "D", 12, 2}, {"e", "E", 0, 0, limit}
    };
    const ge::GraphView graph{"reuse", plan, {}};
    const auto json = test::render(graph, ge::Format::json);
    const auto dot = test::render(graph, ge::Format::dot);
    test::require(json.find(
        R"("total_output_bytes":108,"max_workspace_bytes":64,"arena_extent_bytes":64)") != json.npos);
    test::require(dot.find(
        "total_output_bytes=108, max_workspace_bytes=64, arena_extent_bytes=64") != dot.npos);

    ge::Node bounds[] = {{"x", "A", limit - 1, limit, 1}, {"y", "B", 1}};
    const ge::GraphView exact{"max", bounds, {}};
    for (auto format : test::formats) {
        const auto text = test::render(exact, format);
        test::require(text.find("18446744073709551614") != std::string::npos);
        test::require(text.find("18446744073709551615") != std::string::npos);
    }
    bounds[1].output_bytes = 2;
    test::reject(exact, ge::Error::memory_overflow);
    bounds[1].output_bytes = 1;
    bounds[0].arena_offset_bytes = 2;
    test::reject(exact, ge::Error::memory_overflow);
    return 0;
}
