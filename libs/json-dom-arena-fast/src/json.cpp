// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <charconv>
#include <cstring>

namespace json_arena {
namespace {
using namespace detail;

bool container(Type t) noexcept { return t == Type::Array || t == Type::Object; }

std::string_view string_at(const JsonTape& tape, const TapeNode& node) noexcept {
    return tape.strings().substr(low(node.payload), high(node.payload));
}

// Same three write operations as std::string. Continue counting after a short write.
struct Buffer {
    std::span<char> out;
    std::size_t size = 0;

    void append(const char* s, std::size_t n) {
        if (size < out.size() && n != 0)
            std::memcpy(out.data() + size, s, std::min(n, out.size() - size));
        size += n;
    }
    void append(std::size_t n, char c) {
        if (size < out.size())
            std::memset(out.data() + size, c, std::min(n, out.size() - size));
        size += n;
    }
    void push_back(char c) {
        if (size < out.size()) out[size] = c;
        ++size;
    }
};

template<class Out>
void quoted(Out& out, std::string_view text) {
    constexpr char hex[] = "0123456789abcdef";
    out.push_back('"');
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto ch = static_cast<unsigned char>(text[i]);
        if (ch >= 0x20 && ch != '"' && ch != '\\') continue;
        out.append(text.data() + start, i - start);
        start = i + 1;
        out.push_back('\\');
        switch (ch) {
        case '"': case '\\': out.push_back(static_cast<char>(ch)); break;
        case '\n': out.push_back('n'); break;
        case '\r': out.push_back('r'); break;
        case '\t': out.push_back('t'); break;
        case '\b': out.push_back('b'); break;
        case '\f': out.push_back('f'); break;
        default:
            out.append("u00", 3);
            out.push_back(hex[ch >> 4]);
            out.push_back(hex[ch & 15]);
        }
    }
    out.append(text.data() + start, text.size() - start);
    out.push_back('"');
}

template<class Out>
void primitive(Out& out, const JsonTape& tape, const TapeNode& node) {
    char digits[64];
    switch (node.type) {
    case Type::Null: out.append("null", 4); break;
    case Type::Bool:
        if (node.payload) out.append("true", 4);
        else out.append("false", 5);
        break;
    case Type::String: quoted(out, string_at(tape, node)); break;
    case Type::Int64: {
        const auto i = std::bit_cast<std::int64_t>(node.payload);
        const auto r = std::to_chars(digits, digits + sizeof digits, i);
        out.append(digits, static_cast<std::size_t>(r.ptr - digits));
        break;
    }
    case Type::Double: {
        const auto d = std::bit_cast<double>(node.payload);
        const auto r = std::to_chars(digits, digits + sizeof digits, d, std::chars_format::general);
        const std::string_view s(digits, static_cast<std::size_t>(r.ptr - digits));
        out.append(s.data(), s.size());
        // Retain the double tag, including the sign bit of negative zero.
        if (s.find_first_of(".eE") == std::string_view::npos) out.append(".0", 2);
        break;
    }
    default: assert(false);
    }
}

template<class Out>
void serialize(Out& out, const JsonTape& tape, std::uint32_t i, unsigned indent) {
    const auto nodes = tape.nodes();
    std::size_t depth = 0;
    std::uint32_t parent = 0;
    const auto newline = [&] {
        if (indent) {
            out.push_back('\n');
            out.append(depth * indent, ' ');
        }
    };
    for (;;) {
        const auto& node = nodes[i];
        if (container(node.type)) {
            out.push_back(node.type == Type::Object ? '{' : '[');
            parent = i++;
            ++depth;
        } else {
            primitive(out, tape, node);
            ++i;
        }

        // A chain of enclosing containers can end at the same tape index.
        while (depth != 0 && i == nodes[parent].next) {
            const auto& closed = nodes[parent];
            --depth;
            if (low(closed.payload)) newline();
            out.push_back(closed.type == Type::Object ? '}' : ']');
            parent = high(closed.payload);
        }
        if (depth == 0) return;

        if (i != parent + 1) out.push_back(',');
        newline();
        if (nodes[parent].type == Type::Object) {
            quoted(out, string_at(tape, nodes[i++]));
            out.push_back(':');
            if (indent) out.push_back(' ');
        }
    }
}

} // namespace

const TapeNode& JsonValue::node() const noexcept {
    assert(tape_);
    return tape_->nodes()[index_];
}

Type JsonValue::type() const noexcept { return tape_ ? node().type : Type::Invalid; }

bool JsonValue::as_bool() const noexcept {
    assert(type() == Type::Bool);
    return node().payload != 0;
}
std::int64_t JsonValue::as_int64() const noexcept {
    assert(type() == Type::Int64);
    return std::bit_cast<std::int64_t>(node().payload);
}
double JsonValue::as_double() const noexcept {
    assert(type() == Type::Double);
    return std::bit_cast<double>(node().payload);
}
std::string_view JsonValue::as_string() const noexcept {
    assert(type() == Type::String);
    return string_at(*tape_, node());
}
std::size_t JsonValue::size() const noexcept {
    return container(type()) ? detail::low(node().payload) : 0;
}

JsonValue::iterator JsonValue::begin() const noexcept {
    if (!container(type())) return {};
    return {tape_, index_ + 1, type() == Type::Object};
}
JsonValue::iterator JsonValue::end() const noexcept {
    if (!container(type())) return {};
    return {tape_, node().next, type() == Type::Object};
}
JsonValue JsonValue::iterator::operator*() const noexcept {
    return {tape_, pos_ + static_cast<std::uint32_t>(object_)};
}
std::string_view JsonValue::iterator::key() const noexcept {
    return object_ ? JsonValue(tape_, pos_).as_string() : std::string_view{};
}
JsonValue::iterator& JsonValue::iterator::operator++() noexcept {
    pos_ = (**this).node().next;
    return *this;
}
JsonValue::iterator JsonValue::iterator::operator++(int) noexcept {
    auto prev = *this;
    ++*this;
    return prev;
}

JsonValue JsonValue::at(std::size_t index) const noexcept {
    if (type() != Type::Array || index >= size()) return {};
    auto it = begin();
    for (std::size_t i = 0; i < index; ++i) ++it;
    return *it;
}
JsonValue JsonValue::find(std::string_view key) const noexcept {
    if (type() == Type::Object) {
        for (auto it = begin(), last = end(); it != last; ++it)
            if (it.key() == key) return *it;
    }
    return {};
}

std::string JsonValue::dump(unsigned indent) const {
    std::string out;
    dump(out, indent);
    return out;
}
void JsonValue::dump(std::string& out, unsigned indent) const {
    out.clear();
    if (tape_) serialize(out, *tape_, index_, indent);
}
std::size_t JsonValue::dump(std::span<char> out, unsigned indent) const {
    Buffer buffer{out};
    if (tape_) serialize(buffer, *tape_, index_, indent);
    return buffer.size;
}
} // namespace json_arena
