#include "detail.hpp"

#include <algorithm>
#include <limits>

namespace graph_export::detail {
namespace {

bool valid_utf8(std::string_view text) noexcept {
    std::size_t i = 0;
    while (i < text.size()) {
        const auto lead = static_cast<unsigned char>(text[i++]);
        if (lead < 0x80) continue;
        if (lead < 0xc2 || lead > 0xf4) return false;

        const std::size_t extra = lead < 0xe0 ? 1 : (lead < 0xf0 ? 2 : 3);
        if (extra > text.size() - i) return false;

        // Restrict the first continuation to exclude overlong encodings,
        // surrogate code points and values beyond U+10FFFF.
        const auto first = static_cast<unsigned char>(text[i]);
        if ((lead == 0xe0 && first < 0xa0) || (lead == 0xed && first > 0x9f) ||
            (lead == 0xf0 && first < 0x90) || (lead == 0xf4 && first > 0x8f)) {
            return false;
        }
        for (std::size_t j = 0; j < extra; ++j) {
            if ((static_cast<unsigned char>(text[i++]) & 0xc0) != 0x80) return false;
        }
    }
    return true;
}

} // namespace

Error inspect(GraphView graph, Memory& memory) noexcept {
    if (!valid_utf8(graph.name)) return Error::invalid_utf8;
    constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();
    for (const auto& node : graph.nodes) {
        if (!valid_utf8(node.name) || !valid_utf8(node.op)) return Error::invalid_utf8;
        if (node.output_bytes > limit - memory.total_output_bytes) {
            return Error::memory_overflow;
        }
        memory.total_output_bytes += node.output_bytes;
        memory.max_workspace_bytes = (std::max)(memory.max_workspace_bytes, node.workspace_bytes);

        // Empty ranges consume no arena space, even at a nonzero offset.
        if (node.arena_offset_bytes && node.output_bytes != 0) {
            const auto offset = *node.arena_offset_bytes;
            if (node.output_bytes > limit - offset) return Error::memory_overflow;
            memory.arena_extent_bytes =
                (std::max)(memory.arena_extent_bytes, offset + node.output_bytes);
        }
    }
    for (const auto& edge : graph.edges) {
        if (edge.from >= graph.nodes.size() || edge.to >= graph.nodes.size()) {
            return Error::invalid_endpoint;
        }
    }
    return Error::none;
}

} // namespace graph_export::detail
