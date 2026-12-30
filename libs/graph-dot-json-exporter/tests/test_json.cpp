#include "support.hpp"

int main() {
    const auto empty = test::render({}, ge::Format::json);
    test::require(empty ==
        R"({"name":"","memory":{"total_output_bytes":0,"max_workspace_bytes":0,"arena_extent_bytes":0},)"
        R"("nodes":[],"edges":[]})" "\n");

    const auto text = test::render(test::sample, ge::Format::json);
    const std::string_view expected =
        R"({"name":"step","memory":{"total_output_bytes":48,"max_workspace_bytes":8,"arena_extent_bytes":16},)"
        R"("nodes":[{"id":0,"name":"x","op":"Input","output_bytes":32,"workspace_bytes":0,)"
        R"("arena_offset_bytes":null,"fusion_group":null},)"
        R"({"id":1,"name":"y","op":"Add","output_bytes":16,"workspace_bytes":8,)"
        R"("arena_offset_bytes":0,"fusion_group":7}],)"
        R"("edges":[{"from":0,"to":1,"from_port":2,"to_port":3}]})" "\n";
    test::require(text == expected);
    return 0;
}
