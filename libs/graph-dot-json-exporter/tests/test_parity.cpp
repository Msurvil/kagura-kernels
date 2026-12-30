#include "support.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <random>

namespace test {

// Consume each numeric attribute once, checking its full decimal value and order.
void number(std::string_view& rest, ge::Format format, std::string_view key,
            std::uint64_t expected) {
    std::string marker;
    if (format == ge::Format::json) marker += '"';
    marker += key;
    marker += format == ge::Format::json ? "\":" : "=";
    const auto pos = rest.find(marker);
    test::require(pos != rest.npos);
    rest.remove_prefix(pos + marker.size());
    std::uint64_t actual = 0;
    const auto parsed = std::from_chars(rest.data(), rest.data() + rest.size(), actual);
    test::require(parsed.ec == std::errc{} && actual == expected);
    rest.remove_prefix(static_cast<std::size_t>(parsed.ptr - rest.data()));
    test::require(rest.find_first_of(",}]") == 0);
}

} // namespace test

int main() {
    std::mt19937 random(7421);
    std::array<ge::Node, 257> nodes{};
    std::array<ge::Edge, 257> edges{};
    std::uint64_t sum = 0, workspace = 0, extent = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto bytes = 1ULL + random();
        const auto offset = static_cast<std::uint64_t>(random()) << 20;
        nodes[i] = {"layer", "Mix", bytes, random(), offset, static_cast<std::uint32_t>(i / 4)};
        edges[i] = {i, random() % nodes.size()};
        sum += bytes;
        workspace = (std::max)(workspace, nodes[i].workspace_bytes);
        extent = (std::max)(extent, nodes[i].output_bytes + offset);
    }
    const ge::GraphView graph{"seeded", nodes, edges};
    for (auto format : test::formats) {
        const auto document = test::render(graph, format);
        test::require(document == test::render(graph, format));
        std::string_view rest = document;
        test::number(rest, format, "total_output_bytes", sum);
        test::number(rest, format, "max_workspace_bytes", workspace);
        test::number(rest, format, "arena_extent_bytes", extent);
        for (const auto& node : nodes) {
            test::number(rest, format, "output_bytes", node.output_bytes);
            test::number(rest, format, "workspace_bytes", node.workspace_bytes);
            test::number(rest, format, "arena_offset_bytes", *node.arena_offset_bytes);
            test::number(rest, format, "fusion_group", *node.fusion_group);
        }
    }
    return 0;
}
