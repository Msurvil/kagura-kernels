#pragma once

#include "graph_export/graph.hpp"

namespace graph_export {

enum class Format { dot, json };

enum class Error {
    none,
    invalid_format,
    invalid_utf8,
    invalid_endpoint,
    memory_overflow,
    size_overflow,
    insufficient_space
};

struct Result {
    Error error;
    // Exact document length, including the final LF. Zero on validation or size errors.
    std::size_t bytes;

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return error == Error::none;
    }
};

// Both operations validate the graph, borrow all inputs and use no heap storage.
[[nodiscard]] Result measure(GraphView graph, Format format) noexcept;

// Destination must be disjoint from the graph and its strings. No NUL is appended.
// A short destination receives the prefix and insufficient_space reports the full size.
// Invalid input leaves destination untouched.
[[nodiscard]] Result serialize(GraphView graph, Format format,
                               std::span<char> destination) noexcept;

} // namespace graph_export
