// SPDX-License-Identifier: MIT
#include "runtime.hpp"

namespace chat_template::detail {

Value Renderer::lookup(const std::string& name, Location at) {
    for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
        budget_.spend(name.size(), at);
        if (const auto found = it->find(name); found != it->end()) return found->second;
    }
    budget_.spend(name.size(), at);
    if (const auto it = context_.find(name); it != context_.end()) return it->second;
    return Access::undefined();
}

Value Renderer::item(const Value& base, const Value& key, Location at) {
    const Object* obj = base.get_if<Object>();
    if (const auto* ns = base.get_if<Namespace>()) obj = &namespaces_[ns->index];
    if (obj) {
        if (const auto* name = key.get_if<std::string>()) {
            budget_.spend(name->size(), at);
            const auto it = obj->find(*name);
            if (it != obj->end()) return it->second;
        }
    } else if (const auto* i = key.get_if<Integer>()) {
        const auto* list = base.get_if<Array>();
        const auto* text = base.get_if<std::string>();
        if (!list && !text) return Access::undefined();
        if (text) budget_.spend(text->size(), at);
        const auto size = list ? list->size() : codepoints(*text, at);
        const auto index = *i < 0 ? static_cast<Integer>(size) + *i : *i;
        if (index >= 0 && static_cast<std::uint64_t>(index) < size) {
            if (list) return (*list)[static_cast<std::size_t>(index)];
            std::size_t offset = 0;
            for (Integer j = 0; j < index; ++j) decode(*text, offset, at);
            const auto start = offset;
            decode(*text, offset, at);
            return text->substr(start, offset - start);
        }
    }
    return Access::undefined();
}

Value Renderer::container(const Expr& expr, std::size_t depth) {
    const auto at = expr.at;
    const auto& args = expr.args;
    budget_.allocate(args.size(), at);
    if (expr.op == Op::array) {
        Array list;
        list.reserve(args.size());
        for (Id id : args) list.push_back(eval(id, depth + 1));
        Value result(std::move(list));
        budget_.depth(Access::height(result), at);
        return result;
    }
    Object obj;
    for (std::size_t i = 0; i < args.size(); i += 2) {
        const auto key = eval(args[i], depth + 1);
        const auto& name = string_of(key, at);
        budget_.spend(name.size(), at);
        obj.insert_or_assign(name, eval(args[i + 1], depth + 1));
    }
    if (expr.op == Op::ns) {
        budget_.allocate(1, at);
        namespaces_.push_back(std::move(obj));
        return Access::ns(namespaces_.size() - 1);
    }
    Value result(std::move(obj));
    budget_.depth(Access::height(result), at);
    return result;
}

Value Renderer::eval(Id id, std::size_t depth) {
    const auto& expr = program_.expressions[id];
    const auto at = expr.at;
    budget_.depth(depth, at);
    budget_.spend(1, at);
    const auto& args = expr.args;
    auto child = [&](std::size_t index) { return eval(args[index], depth + 1); };
    switch (expr.op) {
    case Op::literal: return expr.data;
    case Op::variable: return lookup(string_of(expr.data, at), at);
    case Op::array: case Op::object: case Op::ns: return container(expr, depth);
    case Op::call: return call(expr, depth);
    case Op::item: {
        const auto base = child(0);
        return item(base, child(1), at);
    }
    case Op::positive: case Op::negative: {
        const auto n = child(0);
        const bool negate = expr.op == Op::negative;
        if (const auto* i = n.get_if<Integer>()) {
            if (negate && *i == (std::numeric_limits<Integer>::min)())
                fail(ErrorCode::value_error, at, "integer overflow");
            return negate ? -*i : *i;
        }
        if (const auto* d = n.get_if<double>()) return finite_number(negate ? -*d : *d, at);
        fail(ErrorCode::type_error, at, "expected number");
    }
    case Op::logical_not: return !truth(child(0));
    case Op::logical_and: {
        auto a = child(0);
        return truth(a) ? child(1) : a;
    }
    case Op::logical_or: {
        auto a = child(0);
        return truth(a) ? a : child(1);
    }
    case Op::select: return truth(child(0)) ? child(1) : child(2);
    case Op::add: {
        const auto a = child(0);
        return add(a, child(1), at);
    }
    case Op::concat: {
        std::string result;
        format(result, child(0), false, false, budget_, at, depth);
        format(result, child(1), false, false, budget_, at, depth);
        return result;
    }
    case Op::compare: {
        auto left = child(0);
        for (std::size_t i = 1; i < args.size(); ++i) {
            const auto& step = program_.expressions[args[i]];
            auto right = eval(step.args[0], depth + 1);
            if (!compare(step.op, left, right, step.at, depth)) return false;
            left = std::move(right);
        }
        return true;
    }
    default: fail(ErrorCode::syntax_error, at, "unexpected comparison operator");
    }
}

void Renderer::loop(const Node& node, std::size_t depth) {
    const auto at = node.at;
    const auto range = eval(node.expr, depth + 1);
    const auto* list = range.get_if<Array>();
    const auto* obj = range.get_if<Object>();
    const auto* text = range.get_if<std::string>();
    std::size_t length = 0;
    if (list) length = list->size();
    else if (obj) length = obj->size();
    else if (text) {
        budget_.spend(text->size(), at);
        length = codepoints(*text, at);
    } else if (!range.get_if<Undefined>()) {
        fail(ErrorCode::type_error, at, "expected iterable");
    }

    if (!length) {
        if (node.body.size() > 1) execute(node.body[1].body, depth + 1);
        return;
    }

    scopes_.emplace_back();
    auto key = obj ? obj->begin() : Object::const_iterator{};
    std::size_t offset = 0;
    for (std::size_t i = 0; i < length; ++i) {
        budget_.iterate(at);
        budget_.spend(node.name.size() + 1, at);
        Value value;
        if (list) value = (*list)[i];
        else if (obj) {
            budget_.spend(key->first.size(), at);
            value = key->first;
            ++key;
        } else {
            const auto start = offset;
            decode(*text, offset, at);
            value = text->substr(start, offset - start);
        }
        scopes_.back().clear();
        scopes_.back().emplace(node.name, std::move(value));
        if (program_.uses_loop) {
            scopes_.back().emplace("loop", Object{
                {"index0", i}, {"index", i + 1}, {"first", i == 0}, {"last", i + 1 == length},
                {"length", length}});
        }
        execute(node.body[0].body, depth + 1);
    }
    scopes_.pop_back();
}

void Renderer::execute(const std::vector<Node>& nodes, std::size_t depth) {
    for (const auto& node : nodes) {
        const auto at = node.at;
        budget_.depth(depth + 1, at);
        budget_.spend(1, at);
        switch (node.kind) {
        case Kind::text:
            budget_.append(output_, node.name, at, true);
            break;
        case Kind::output:
            format(output_, eval(node.expr, depth + 1), false, true, budget_, at, depth + 1);
            break;
        case Kind::assign: {
            auto value = eval(node.expr, depth + 1);
            budget_.spend(node.name.size() + node.member.size(), at);
            if (node.member.empty()) {
                scopes_.back().insert_or_assign(node.name, std::move(value));
            } else {
                auto target = lookup(node.name, at);
                const auto* ns = target.get_if<Namespace>();
                if (!ns) fail(ErrorCode::type_error, at, "assignment requires a namespace");
                namespaces_[ns->index].insert_or_assign(node.member, std::move(value));
            }
            break;
        }
        case Kind::conditional:
            for (const auto& branch : node.body) {
                if (branch.expr == none || truth(eval(branch.expr, depth + 1))) {
                    execute(branch.body, depth + 1);
                    break;
                }
            }
            break;
        case Kind::loop:
            loop(node, depth);
            break;
        case Kind::branch:
            break;
        }
    }
}

} // namespace chat_template::detail

namespace chat_template {

std::string Template::render(const Context& context, Limits limits) const {
    return detail::Renderer(*program_, context, limits).render();
}

} // namespace chat_template
