// SPDX-License-Identifier: MIT
#pragma once

#include <chat_template/renderer.hpp>

namespace chat_template::detail {

using Array = Value::Array;
using Object = Value::Object;
using Integer = std::int64_t;
using Id = std::size_t;
inline constexpr Id none = static_cast<Id>(-1);
inline constexpr std::size_t hard_depth = 64;

struct Access {
    using Undefined = Value::Undefined;
    using Namespace = Value::Namespace;
    static Value undefined() {
        Value v;
        v.data_ = Undefined{};
        return v;
    }
    static Value ns(std::size_t index) {
        Value v;
        v.data_ = Namespace{index};
        return v;
    }
    static std::size_t height(const Value& v) { return v.height_; }
};

struct Location {
    std::size_t line = 1;
    std::size_t column = 1;
};

[[noreturn]] inline void fail(ErrorCode code, Location at, std::string_view message) {
    throw Error(code, at.line, at.column, message);
}

constexpr bool space(char c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

enum class Op {
    literal, variable, array, object, ns, item, call, negative, positive, logical_not,
    add, concat, logical_and, logical_or, select, compare,
    equal, unequal, less, less_equal, greater, greater_equal, in, not_in
};

struct Expr {
    Op op;
    Location at;
    Value data;
    std::vector<Id> args;
    std::size_t height = 1;
};

enum class Kind { text, output, assign, conditional, loop, branch };

struct Node {
    Kind kind;
    Location at;
    std::string name;
    std::string member;
    Id expr = none;
    std::vector<Node> body;

    Node(Kind k, Location p) : kind(k), at(p) {}
};

struct Program {
    std::vector<Expr> expressions;
    std::vector<Node> body;
    bool uses_loop = false;
};

} // namespace chat_template::detail
