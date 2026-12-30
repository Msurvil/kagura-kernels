#include "detail.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <limits>

namespace graph_export {
namespace {

// Counting and writing follow exactly the same path, including after the buffer fills.
class Writer {
    std::span<char> remaining_;
    std::size_t size_ = 0;
    bool overflow_ = false;

    void append(std::string_view text) noexcept {
        if (text.size() > (std::numeric_limits<std::size_t>::max)() - size_) {
            overflow_ = true;
            return;
        }
        size_ += text.size();
        const auto count = (std::min)(remaining_.size(), text.size());
        if (count != 0) {
            std::memcpy(remaining_.data(), text.data(), count);
            remaining_ = remaining_.subspan(count);
        }
    }

    void append(std::uint64_t value) noexcept {
        char digits[std::numeric_limits<std::uint64_t>::digits10 + 1];
        const auto end = std::to_chars(digits, digits + sizeof digits, value).ptr;
        append(std::string_view(digits, static_cast<std::size_t>(end - digits)));
    }

public:
    explicit Writer(std::span<char> destination) noexcept : remaining_(destination) {}

    template<class... Parts>
    void write(const Parts&... parts) noexcept {
        (append(parts), ...);
    }

    void escaped(std::string_view text, Format format) noexcept {
        constexpr char hex[] = "0123456789abcdef";
        std::size_t start = 0;
        for (std::size_t i = 0; i < text.size(); ++i) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (c >= 0x20 && c != 0x7f && c != '"' && c != '\\') continue;
            append(text.substr(start, i - start));
            start = i + 1;
            switch (c) {
            case '"':  append("\\\""); break;
            case '\\': append("\\\\"); break;
            case '\n': append("\\n"); break;
            default:
                // DOT labels display a literal \u00xx for other control bytes.
                if (format == Format::dot) append("\\");
                const char code[] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
                append(std::string_view(code, sizeof code));
            }
        }
        append(text.substr(start));
    }

    void nullable(std::optional<std::uint64_t> value) noexcept {
        if (value) append(*value);
        else append("null");
    }

    Result finish(std::size_t capacity) const noexcept {
        if (overflow_) return {Error::size_overflow, 0};
        return {size_ > capacity ? Error::insufficient_space : Error::none, size_};
    }
};

void write_json(Writer& out, GraphView graph, const detail::Memory& memory) noexcept {
    out.write("{\"name\":\"");
    out.escaped(graph.name, Format::json);
    out.write("\",\"memory\":{\"total_output_bytes\":", memory.total_output_bytes,
              ",\"max_workspace_bytes\":", memory.max_workspace_bytes,
              ",\"arena_extent_bytes\":", memory.arena_extent_bytes, "},\"nodes\":[");
    for (std::size_t id = 0; id < graph.nodes.size(); ++id) {
        const auto& node = graph.nodes[id];
        if (id != 0) out.write(",");
        out.write("{\"id\":", id, ",\"name\":\"");
        out.escaped(node.name, Format::json);
        out.write("\",\"op\":\"");
        out.escaped(node.op, Format::json);
        out.write("\",\"output_bytes\":", node.output_bytes,
                  ",\"workspace_bytes\":", node.workspace_bytes, ",\"arena_offset_bytes\":");
        out.nullable(node.arena_offset_bytes);
        out.write(",\"fusion_group\":");
        out.nullable(node.fusion_group);
        out.write("}");
    }
    out.write("],\"edges\":[");
    for (std::size_t i = 0; i < graph.edges.size(); ++i) {
        const auto& edge = graph.edges[i];
        if (i != 0) out.write(",");
        out.write("{\"from\":", edge.from, ",\"to\":", edge.to,
                  ",\"from_port\":", edge.from_port, ",\"to_port\":", edge.to_port, "}");
    }
    out.write("]}\n");
}

void write_dot(Writer& out, GraphView graph, const detail::Memory& memory) noexcept {
    out.write("digraph G {\n  graph [label=\"");
    out.escaped(graph.name, Format::dot);
    out.write("\\noutput ", memory.total_output_bytes, " B | max workspace ",
              memory.max_workspace_bytes, " B | arena extent ", memory.arena_extent_bytes,
              " B\", total_output_bytes=", memory.total_output_bytes,
              ", max_workspace_bytes=", memory.max_workspace_bytes,
              ", arena_extent_bytes=", memory.arena_extent_bytes, "];\n");
    for (std::size_t id = 0; id < graph.nodes.size(); ++id) {
        const auto& node = graph.nodes[id];
        out.write("  n", id, " [label=\"");
        out.escaped(node.name, Format::dot);
        out.write(" (");
        out.escaped(node.op, Format::dot);
        out.write(")\\noutput ", node.output_bytes, " B | workspace ", node.workspace_bytes, " B");
        if (node.arena_offset_bytes) out.write(" | offset ", *node.arena_offset_bytes, " B");
        if (node.fusion_group) out.write(" | group ", *node.fusion_group);
        out.write("\", output_bytes=", node.output_bytes, ", workspace_bytes=", node.workspace_bytes);
        if (node.arena_offset_bytes) out.write(", arena_offset_bytes=", *node.arena_offset_bytes);
        if (node.fusion_group) out.write(", fusion_group=", *node.fusion_group);
        out.write("];\n");
    }
    for (const auto& edge : graph.edges) {
        out.write("  n", edge.from, " -> n", edge.to, " [from_port=", edge.from_port,
                  ", to_port=", edge.to_port, "];\n");
    }
    out.write("}\n");
}

Result render(GraphView graph, Format format, std::span<char> destination,
              std::size_t capacity) noexcept {
    if (format != Format::dot && format != Format::json) return {Error::invalid_format, 0};
    detail::Memory memory;
    if (auto error = detail::inspect(graph, memory); error != Error::none) return {error, 0};

    Writer out(destination);
    if (format == Format::dot) write_dot(out, graph, memory);
    else write_json(out, graph, memory);
    return out.finish(capacity);
}

} // namespace

Result measure(GraphView graph, Format format) noexcept {
    return render(graph, format, {}, (std::numeric_limits<std::size_t>::max)());
}

Result serialize(GraphView graph, Format format, std::span<char> destination) noexcept {
    return render(graph, format, destination, destination.size());
}

} // namespace graph_export
