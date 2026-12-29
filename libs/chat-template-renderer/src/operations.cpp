// SPDX-License-Identifier: MIT
#include "runtime.hpp"

#include <algorithm>

namespace chat_template::detail {

bool truth(const Value& value) {
    if (const auto* b = value.get_if<bool>()) return *b;
    if (const auto* s = value.get_if<std::string>()) return !s->empty();
    if (const auto* i = value.get_if<Integer>()) return *i != 0;
    if (const auto* d = value.get_if<double>()) return *d != 0;
    if (const auto* a = value.get_if<Array>()) return !a->empty();
    if (const auto* o = value.get_if<Object>()) return !o->empty();
    return value.get_if<Namespace>() != nullptr;
}

const std::string& string_of(const Value& value, Location at) {
    if (const auto* s = value.get_if<std::string>()) return *s;
    fail(ErrorCode::type_error, at, "expected string");
}

namespace {

// The caller charges for scanning the haystack. Bound repeated prefix comparisons too.
std::size_t search(std::string_view text, std::string_view needle, std::size_t start,
                   Budget& budget, Location at) {
    if (needle.empty()) return start;
    while (start < text.size()) {
        const auto pos = text.find(needle.front(), start);
        if (pos == text.npos || text.size() - pos < needle.size()) break;
        budget.spend(needle.size(), at);
        if (text.substr(pos).starts_with(needle)) return pos;
        start = pos + 1;
    }
    return text.npos;
}

bool numeric(const Value& v) { return v.get_if<Integer>() || v.get_if<double>(); }

template<class T>
int order(T a, T b) {
    return (a > b) - (a < b);
}

// Avoid rounding large integers to double or casting out-of-range doubles to int64.
int mixed_order(Integer i, double d) {
    if (d >= 0x1p63) return -1;
    if (d < -0x1p63) return 1;
    const auto integral = static_cast<Integer>(d);
    if (i != integral) return order(i, integral);
    return order(static_cast<double>(i), d);
}

int numeric_order(const Value& a, const Value& b, Location at) {
    const auto* ai = a.get_if<Integer>();
    const auto* bi = b.get_if<Integer>();
    if (ai && bi) return order(*ai, *bi);
    if (ai) return mixed_order(*ai, finite_number(*b.get_if<double>(), at));
    if (bi) return -mixed_order(*bi, finite_number(*a.get_if<double>(), at));
    return order(finite_number(*a.get_if<double>(), at), finite_number(*b.get_if<double>(), at));
}

} // namespace

Value Renderer::add(const Value& a, const Value& b, Location at) {
    if (const auto* s = a.get_if<std::string>()) {
        const auto& t = string_of(b, at);
        budget_.spend(s->size(), at);
        budget_.spend(t.size(), at);
        return *s + t;
    }
    if (const auto* first = a.get_if<Array>()) {
        const auto* second = b.get_if<Array>();
        if (!second) fail(ErrorCode::type_error, at, "expected list");
        budget_.allocate(first->size(), at);
        budget_.allocate(second->size(), at);
        Array result = *first;
        result.insert(result.end(), second->begin(), second->end());
        Value value(std::move(result));
        budget_.depth(Access::height(value), at);
        return value;
    }
    if (!numeric(a) || !numeric(b)) fail(ErrorCode::type_error, at, "incompatible operands for +");
    const auto* ai = a.get_if<Integer>();
    const auto* bi = b.get_if<Integer>();
    if (ai && bi) {
        if ((*bi > 0 && *ai > (std::numeric_limits<Integer>::max)() - *bi) ||
            (*bi < 0 && *ai < (std::numeric_limits<Integer>::min)() - *bi))
            fail(ErrorCode::value_error, at, "integer overflow");
        return *ai + *bi;
    }
    const auto x = ai ? static_cast<double>(*ai) : *a.get_if<double>();
    const auto y = bi ? static_cast<double>(*bi) : *b.get_if<double>();
    return finite_number(x + y, at);
}

bool Renderer::equal(const Value& a, const Value& b, Location at, std::size_t depth) {
    budget_.depth(depth, at);
    budget_.spend(1, at);
    if (numeric(a)) return numeric(b) && numeric_order(a, b, at) == 0;
    if (const auto* s = a.get_if<std::string>()) {
        const auto* t = b.get_if<std::string>();
        if (!t || s->size() != t->size()) return false;
        budget_.spend(s->size(), at);
        return *s == *t;
    }
    if (const auto* x = a.get_if<bool>()) {
        const auto* y = b.get_if<bool>();
        return y && *x == *y;
    }
    if (const auto* x = a.get_if<Namespace>()) {
        const auto* y = b.get_if<Namespace>();
        return y && x->index == y->index;
    }
    if (const auto* x = a.get_if<Array>()) {
        const auto* y = b.get_if<Array>();
        if (!y || x->size() != y->size()) return false;
        for (std::size_t i = 0; i < x->size(); ++i)
            if (!equal((*x)[i], (*y)[i], at, depth + 1)) return false;
        return true;
    }
    if (const auto* x = a.get_if<Object>()) {
        const auto* y = b.get_if<Object>();
        if (!y || x->size() != y->size()) return false;
        auto other = y->begin();
        for (const auto& [key, child] : *x) {
            budget_.spend(key.size(), at);
            if (key != other->first || !equal(child, other->second, at, depth + 1)) return false;
            ++other;
        }
        return true;
    }
    if (a.get_if<Undefined>()) return b.get_if<Undefined>() != nullptr;
    return b.get_if<std::monostate>() != nullptr;
}

bool Renderer::contains(const Value& set, const Value& value, Location at, std::size_t depth) {
    if (const auto* a = set.get_if<Array>()) {
        for (const auto& item : *a)
            if (equal(item, value, at, depth + 1)) return true;
        return false;
    }
    if (const auto* s = set.get_if<std::string>()) {
        budget_.spend(s->size(), at);
        return search(*s, string_of(value, at), 0, budget_, at) != s->npos;
    }
    if (const auto* obj = set.get_if<Object>()) {
        const auto* key = value.get_if<std::string>();
        if (!key) return false;
        budget_.spend(key->size(), at);
        return obj->contains(*key);
    }
    if (set.get_if<Undefined>()) return false;
    fail(ErrorCode::type_error, at, "expected iterable for membership test");
}

bool Renderer::compare(Op op, const Value& a, const Value& b, Location at, std::size_t depth) {
    if (op == Op::equal || op == Op::unequal) return equal(a, b, at, depth) == (op == Op::equal);
    if (op == Op::in || op == Op::not_in) return contains(b, a, at, depth) == (op == Op::in);
    int result;
    if (numeric(a) && numeric(b)) result = numeric_order(a, b, at);
    else {
        const auto& s = string_of(a, at);
        const auto& t = string_of(b, at);
        budget_.spend(std::min(s.size(), t.size()), at);
        result = s.compare(t);
    }
    if (op == Op::less) return result < 0;
    if (op == Op::less_equal) return result <= 0;
    if (op == Op::greater) return result > 0;
    return result >= 0;
}

Value Renderer::split(std::string_view text, const Value* separator, Location at) {
    Array parts;
    auto push = [&](std::string_view part) {
        budget_.allocate(1, at);
        parts.emplace_back(part);
    };
    std::size_t start = 0;
    if (separator) {
        const auto& sep = string_of(*separator, at);
        if (sep.empty()) fail(ErrorCode::value_error, at, "empty separator");
        for (;;) {
            auto end = search(text, sep, start, budget_, at);
            if (end == text.npos) {
                push(text.substr(start));
                break;
            }
            push(text.substr(start, end - start));
            start = end + sep.size();
        }
    } else {
        while (start < text.size()) {
            if (space(text[start])) {
                ++start;
                continue;
            }
            auto end = start + 1;
            while (end < text.size() && !space(text[end])) ++end;
            push(text.substr(start, end - start));
            start = end;
        }
    }
    return parts;
}

Value Renderer::call(const Expr& expr, std::size_t depth) {
    const auto at = expr.at;
    const auto& name = string_of(expr.data, at);
    const auto& args = expr.args;
    const Value base = eval(args[0], depth + 1);
    if (name == "default") {
        if (base.get_if<Undefined>() || (args.size() == 3 && truth(eval(args[2], depth + 1)) &&
                                        !truth(base)))
            return args.size() > 1 ? eval(args[1], depth + 1) : Value("");
        return base;
    }
    if (name == "tojson") {
        std::string result;
        format(result, base, true, false, budget_, at, depth);
        return result;
    }
    if (name == "length") {
        if (const auto* list = base.get_if<Array>()) return list->size();
        if (const auto* obj = base.get_if<Object>()) return obj->size();
        if (base.get_if<Undefined>()) return 0;
        const auto& text = string_of(base, at);
        budget_.spend(text.size(), at);
        return codepoints(text, at);
    }

    const auto& text = string_of(base, at);
    const auto arg = args.size() == 2 ? eval(args[1], depth + 1) : Value();
    if (name == "startswith" || name == "endswith") {
        const auto& pattern = string_of(arg, at);
        budget_.spend(pattern.size(), at);
        return name == "startswith" ? text.starts_with(pattern) : text.ends_with(pattern);
    }
    budget_.spend(text.size(), at);
    if (name == "split") return split(text, args.size() == 2 ? &arg : nullptr, at);
    if (name == "trim") {
        std::string_view trimmed(text);
        while (!trimmed.empty() && space(trimmed.front())) trimmed.remove_prefix(1);
        while (!trimmed.empty() && space(trimmed.back())) trimmed.remove_suffix(1);
        return trimmed;
    }
    std::string result = text;
    for (char& c : result) {
        if (name == "lower" && c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (name == "upper" && c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    }
    return result;
}

} // namespace chat_template::detail
