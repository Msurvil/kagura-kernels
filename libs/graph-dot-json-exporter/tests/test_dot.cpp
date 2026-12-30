#include "support.hpp"

int main() {
    const std::string_view empty = R"(digraph G {
  graph [label="\noutput 0 B | max workspace 0 B | arena extent 0 B", total_output_bytes=0, max_workspace_bytes=0, arena_extent_bytes=0];
}
)";
    test::require(test::render({}, ge::Format::dot) == empty);

    const std::string_view expected = R"(digraph G {
  graph [label="step\noutput 48 B | max workspace 8 B | arena extent 16 B", total_output_bytes=48, max_workspace_bytes=8, arena_extent_bytes=16];
  n0 [label="x (Input)\noutput 32 B | workspace 0 B", output_bytes=32, workspace_bytes=0];
  n1 [label="y (Add)\noutput 16 B | workspace 8 B | offset 0 B | group 7", output_bytes=16, workspace_bytes=8, arena_offset_bytes=0, fusion_group=7];
  n0 -> n1 [from_port=2, to_port=3];
}
)";
    test::require(test::render(test::sample, ge::Format::dot) == expected);
    return 0;
}
