#include "support.hpp"

#include <limits>

int main() {
    constexpr auto port = (std::numeric_limits<std::uint32_t>::max)();
    const ge::Node nodes[] = {{"dup", "A"}, {"dup", "A"}, {"", "", 0, 0, 0, 0}};
    const ge::Edge edges[] = {{1, 0}, {0, 1, port, 0}, {0, 1}, {0, 1}, {0, 0, 0, port}};
    const ge::GraphView graph{"cycle", nodes, edges};
    const auto json = test::render(graph, ge::Format::json);
    const auto dot = test::render(graph, ge::Format::dot);
    test::require(json.find(R"("id":2,"name":"","op":"")") != json.npos);
    test::require(dot.find(R"(n2 [label=" ()\noutput 0 B | workspace 0 B | offset 0 B | group 0")") != dot.npos);
    test::require(json.ends_with(
        R"("edges":[{"from":1,"to":0,"from_port":0,"to_port":0},)"
        R"({"from":0,"to":1,"from_port":4294967295,"to_port":0},)"
        R"({"from":0,"to":1,"from_port":0,"to_port":0},)"
        R"({"from":0,"to":1,"from_port":0,"to_port":0},)"
        R"({"from":0,"to":0,"from_port":0,"to_port":4294967295}]})" "\n"));
    test::require(dot.ends_with(
        "  n1 -> n0 [from_port=0, to_port=0];\n"
        "  n0 -> n1 [from_port=4294967295, to_port=0];\n"
        "  n0 -> n1 [from_port=0, to_port=0];\n"
        "  n0 -> n1 [from_port=0, to_port=0];\n"
        "  n0 -> n0 [from_port=0, to_port=4294967295];\n}\n"));
    return 0;
}
