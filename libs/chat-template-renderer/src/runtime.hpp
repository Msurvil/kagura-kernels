// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

namespace chat_template::detail {

using Undefined = Access::Undefined;
using Namespace = Access::Namespace;

struct Budget {
    Limits remaining;

    void spend(std::size_t units, Location at) {
        if (units > remaining.max_work) fail(ErrorCode::work_limit, at, "work limit");
        remaining.max_work -= units;
    }
    void allocate(std::size_t items, Location at) {
        if (items > remaining.max_work / 32) fail(ErrorCode::work_limit, at, "container limit");
        remaining.max_work -= items * 32;
    }
    void depth(std::size_t level, Location at) const {
        if (level > hard_depth || level > remaining.max_depth)
            fail(ErrorCode::depth_limit, at, "render nesting limit");
    }
    void iterate(Location at) {
        if (remaining.max_iterations == 0)
            fail(ErrorCode::iteration_limit, at, "loop iteration limit");
        --remaining.max_iterations;
    }
    void append(std::string& dest, std::string_view s, Location at, bool output) {
        if (output && s.size() > remaining.max_output_bytes - dest.size())
            fail(ErrorCode::output_limit, at, "output byte limit");
        spend(s.size(), at);
        dest.append(s);
    }
};

// Advance by one Unicode scalar, rejecting invalid or truncated UTF-8.
unsigned decode(std::string_view s, std::size_t& offset, Location at);
std::size_t codepoints(std::string_view s, Location at);
void format(std::string& dest, const Value& value, bool json, bool output,
            Budget& budget, Location at, std::size_t depth);

class Renderer {
    const Program& program_;
    const Context& context_;
    Budget budget_;
    std::string output_;
    std::vector<Object> scopes_{1};
    // Namespace references are indices, so aliases and self-references cannot leak.
    std::vector<Object> namespaces_;

    Value lookup(const std::string& name, Location at);
    Value item(const Value& base, const Value& key, Location at);
    Value container(const Expr& expr, std::size_t depth);
    Value call(const Expr& expr, std::size_t depth);
    Value eval(Id id, std::size_t depth);
    void loop(const Node& node, std::size_t depth);
    void execute(const std::vector<Node>& nodes, std::size_t depth);

    Value split(std::string_view text, const Value* separator, Location at);
    Value add(const Value& a, const Value& b, Location at);
    bool equal(const Value& a, const Value& b, Location at, std::size_t depth);
    bool contains(const Value& set, const Value& value, Location at, std::size_t depth);
    bool compare(Op op, const Value& a, const Value& b, Location at, std::size_t depth);

public:
    Renderer(const Program& program, const Context& context, Limits limits)
        : program_(program), context_(context), budget_{limits} {}
    std::string render() {
        execute(program_.body, 0);
        return std::move(output_);
    }
};

bool truth(const Value& value);
const std::string& string_of(const Value& value, Location at);
double finite_number(double number, Location at);

} // namespace chat_template::detail
