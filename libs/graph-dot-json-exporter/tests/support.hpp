#pragma once

#include "graph_export/exporter.hpp"

#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <string>

namespace ge = graph_export;

namespace test {

inline constexpr ge::Format formats[] = {ge::Format::json, ge::Format::dot};

inline void require(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "%s:%u check failed\n", where.file_name(), static_cast<unsigned>(where.line()));
        std::abort();
    }
}

inline std::string render(ge::GraphView graph, ge::Format format) {
    const auto size = ge::measure(graph, format);
    test::require(size && size.bytes > 0);
    std::string text(size.bytes, '?');
    const auto result = ge::serialize(graph, format, text);
    test::require(result && result.bytes == text.size() && text.back() == '\n');
    return text;
}

inline void reject(ge::GraphView graph, ge::Error error) {
    for (auto format : test::formats) {
        const auto size = ge::measure(graph, format);
        test::require(size.error == error && size.bytes == 0);
        std::string target(1024, '#');
        const auto result = ge::serialize(graph, format, target);
        test::require(result.error == error && result.bytes == 0);
        test::require(target.find_first_not_of('#') == std::string::npos);
    }
}

inline constexpr ge::Node nodes[] = {{"x", "Input", 32}, {"y", "Add", 16, 8, 0, 7}};
inline constexpr ge::Edge edges[] = {{0, 1, 2, 3}};
inline constexpr ge::GraphView sample{"step", test::nodes, test::edges};

} // namespace test
