#include "reward_core/math.hpp"

#include "ascii.hpp"
#include "rational.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace reward_core {
namespace {
using detail::digit;
using detail::letter;
using detail::skip_space;

enum class Op { literal, variable, pi, neg, root, add, sub, mul, div, pow };

struct Instruction {
    Op op;
    std::int64_t num;
    std::int64_t den;
};

struct Program {
    Instruction code[max_instructions];
    std::size_t size = 0;
    char variable = 0;
};

// Recursive descent only during compilation. Evaluating a program at a
// different point reuses the same postfix instruction stream.
class Parser {
    std::string_view rest;
    Program& program;
    MathError error = MathError::none;

    bool fail(MathError why = MathError::syntax) noexcept {
        if (error == MathError::none) error = why;
        return false;
    }

    bool emit(Op op, Rational r = {}) noexcept {
        if (program.size == max_instructions) return fail(MathError::limit);
        program.code[program.size++] = {op, r.numerator, r.denominator};
        return true;
    }

    char peek() noexcept {
        skip_space(rest);
        return rest.empty() ? '\0' : rest.front();
    }

    bool take(char c) noexcept {
        if (peek() != c) return false;
        rest.remove_prefix(1);
        return true;
    }

    bool word(std::string_view token) noexcept {
        skip_space(rest);
        if (!rest.starts_with(token) || (rest.size() > token.size() && letter(rest[token.size()])))
            return false;
        rest.remove_prefix(token.size());
        return true;
    }

    bool number(bool& negative) noexcept {
        const auto original = rest;
        while (!rest.empty() && digit(rest.front())) rest.remove_prefix(1);
        if (rest.starts_with('.')) {
            rest.remove_prefix(1);
            while (!rest.empty() && digit(rest.front())) rest.remove_prefix(1);
        }
        const auto mantissa = original.substr(0, original.size() - rest.size());
        if (mantissa == ".") return fail();
        int exponent = 0;
        if (rest.starts_with('e') || rest.starts_with('E')) {
            rest.remove_prefix(1);
            const bool minus = rest.starts_with('-');
            if (minus || rest.starts_with('+')) rest.remove_prefix(1);
            if (rest.empty() || !digit(rest.front())) return fail();
            while (!rest.empty() && digit(rest.front())) {
                exponent = 10 * exponent + (rest.front() - '0');
                if (exponent > 8192) return fail(MathError::overflow);
                rest.remove_prefix(1);
            }
            if (minus) exponent = -exponent;
        }
        // A leading sign belongs outside exponentiation. Otherwise parse
        // it with the magnitude so the most negative integer is usable.
        const bool signed_literal = negative && peek() != '^';
        const auto value = detail::decimal(mantissa, exponent, signed_literal);
        if (!value) return fail(value.error);
        if (signed_literal) negative = false;
        return emit(Op::literal, value.fraction);
    }

    bool group(unsigned depth, char open, char close) noexcept {
        return (take(open) && expression(depth + 1) && take(close)) || fail();
    }

    bool primary(unsigned depth, bool& negative) noexcept {
        const char c = peek();
        if (digit(c) || c == '.') return number(negative);
        if (c == '(') return group(depth, '(', ')');
        if (c == '{') return group(depth, '{', '}');
        if (word("\\left")) {
            return (take('(') && expression(depth + 1) && word("\\right") && take(')')) || fail();
        }
        if (word("\\boxed")) return group(depth, '{', '}');
        if (word("\\frac") || word("\\dfrac") || word("\\tfrac")) {
            return group(depth, '{', '}') && group(depth, '{', '}') && emit(Op::div);
        }
        if (word("\\sqrt") || word("sqrt")) {
            return (peek() == '(' ? group(depth, '(', ')') : group(depth, '{', '}')) && emit(Op::root);
        }
        if (word("\\pi") || word("pi")) return emit(Op::pi);
        if (!letter(c) || (rest.size() > 1 && letter(rest[1]))) return fail();
        if (program.variable && program.variable != c) return fail(MathError::multiple_variables);
        program.variable = c;
        rest.remove_prefix(1);
        return emit(Op::variable);
    }

    bool unary(unsigned depth) noexcept {
        if (depth > max_depth) return fail(MathError::limit);
        if (take('+')) return unary(depth + 1);
        bool negative = take('-');
        if (negative && (peek() == '+' || peek() == '-'))
            return unary(depth + 1) && emit(Op::neg);
        if (!primary(depth, negative)) return false;
        if (take('^') && !(unary(depth + 1) && emit(Op::pow))) return false;
        return !negative || emit(Op::neg);
    }

    bool term(unsigned depth) noexcept {
        if (!unary(depth)) return false;
        for (;;) {
            Op op = Op::mul;
            if (take('/') || word("\\div")) op = Op::div;
            else if (!take('*') && !word("\\cdot") && !word("\\times")) {
                const char c = peek();
                if (rest.starts_with("\\right") ||
                    !(c == '(' || c == '{' || c == '\\' || letter(c))) return true;
            }
            if (!unary(depth) || !emit(op)) return false;
        }
    }

    bool expression(unsigned depth) noexcept {
        if (!term(depth)) return false;
        while (peek() == '+' || peek() == '-') {
            const Op op = rest.front() == '+' ? Op::add : Op::sub;
            rest.remove_prefix(1);
            if (!term(depth) || !emit(op)) return false;
        }
        return true;
    }

public:
    Parser(std::string_view input, Program& out) noexcept : rest(input), program(out) {}

    MathError parse() noexcept {
        if (rest.size() > max_expression_bytes) return MathError::limit;
        if (!expression(0)) return error;
        skip_space(rest);
        return rest.empty() ? MathError::none : MathError::syntax;
    }
};

Evaluation approximate(double value) noexcept {
    if (!std::isfinite(value)) return {MathError::overflow};
    return {MathError::none, false, {}, value};
}

Evaluation binary(Op op, const Evaluation& a, const Evaluation& b) noexcept {
    if (a.exact && b.exact) {
        if (op == Op::add || op == Op::sub)
            return detail::add(a.fraction, b.fraction, op == Op::sub);
        if (op == Op::mul || op == Op::div)
            return detail::multiply(a.fraction, b.fraction, op == Op::div);
        if (b.fraction.denominator == 1)
            return detail::power(a.fraction, b.fraction.numerator);
        if (b.fraction == Rational{1, 2}) return detail::root(a.fraction);
    }

    const double x = a.value, y = b.value;
    if (op == Op::add) return approximate(x + y);
    if (op == Op::sub) return approximate(x - y);
    if (op == Op::div && y == 0) return {MathError::division_by_zero};
    double result;
    if (op == Op::pow) {
        if (x == 0 && y < 0) return {MathError::division_by_zero};
        if ((x == 0 && y == 0) || (x < 0 && (b.exact ? b.fraction.denominator != 1
                                                       : std::trunc(y) != y)))
            return {MathError::domain};
        // Conversion to double can erase the parity of large integer exponents.
        if (x < 0 && b.exact) {
            result = std::pow(-x, y);
            if (b.fraction.numerator % 2 != 0) result = -result;
        } else {
            result = std::pow(x, y);
        }
        if (result == 0 && x != 0) return {MathError::overflow};
    } else {
        result = op == Op::mul ? x * y : x / y;
        if (result == 0 && x != 0 && y != 0) return {MathError::overflow};
    }
    return approximate(result);
}

Evaluation execute(const Program& program, Rational variable) noexcept {
    // Each pair of leaves needs a binary instruction to join them.
    Evaluation stack[(max_instructions + 1) / 2];
    std::size_t top = 0;
    for (std::size_t i = 0; i < program.size; ++i) {
        const auto& ins = program.code[i];
        switch (ins.op) {
        case Op::literal: stack[top++] = detail::exact({ins.num, ins.den}); break;
        case Op::variable: stack[top++] = detail::exact(variable); break;
        case Op::pi: stack[top++] = approximate(std::numbers::pi); break;
        case Op::neg: {
            auto& v = stack[top - 1];
            v = v.exact ? detail::negate(v.fraction) : approximate(-v.value);
            break;
        }
        case Op::root: {
            auto& v = stack[top - 1];
            if (v.value < 0) return {MathError::domain};
            v = v.exact ? detail::root(v.fraction) : approximate(std::sqrt(v.value));
            break;
        }
        default:
            --top;
            stack[top - 1] = binary(ins.op, stack[top - 1], stack[top]);
            break;
        }
        if (!stack[top - 1]) return stack[top - 1];
    }
    return stack[0];
}

Evaluation evaluate_impl(std::string_view text, bool bound, std::int64_t x) noexcept {
    Program program;
    const auto error = Parser(text, program).parse();
    if (error != MathError::none) return {error};
    if (program.variable && !bound) return {MathError::unbound_variable};
    return execute(program, {x});
}

bool equal_values(const Evaluation& a, const Evaluation& b) noexcept {
    if (a.exact && b.exact) return a.fraction == b.fraction;
    const double scale = std::max(std::abs(a.value), std::abs(b.value));
    return std::abs(a.value - b.value) <= 1e-14 + 1e-12 * scale;
}

// Alternate signs and mix integer and nonintegral probes. Expand the
// search interval if singularities or domain restrictions consume probes.
Rational probe(std::uint64_t& state, unsigned index) noexcept {
    if (index == 4) return {0};
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    const auto sign = index % 2 == 0 ? 1 : -1;
    // Cover both outer signs before the usual probes can fill the quota.
    if (index == 6 || index == 7)
        return {sign * static_cast<std::int64_t>(13 + state % 19)};
    // Probe the interior of (-1,1) as well as the expanding interval.
    if (index % 12U >= 8U) {
        constexpr std::uint64_t primes[] = {5, 7, 11, 13, 17, 19, 23, 29};
        const auto den = primes[(state >> 12) % 8];
        const auto num = static_cast<std::int64_t>(1 + state % (den - 1));
        return {sign * num, static_cast<std::int64_t>(den)};
    }
    const unsigned width = 12U << std::min(index / 24U, 8U);
    const auto magnitude = static_cast<std::int64_t>(1 + state % width);
    if ((index / 2) % 2 == 0) return {sign * magnitude};
    const std::int64_t den = ((state >> 12) & 1U) ? 2 : 3;
    return {sign * (magnitude * den - 1), den};
}

} // namespace

Evaluation evaluate(std::string_view expression) noexcept {
    return evaluate_impl(expression, false, 0);
}

Evaluation evaluate(std::string_view expression, std::int64_t variable) noexcept {
    return evaluate_impl(expression, true, variable);
}

Comparison compare(std::string_view left, std::string_view right, std::uint64_t seed) noexcept {
    Program a, b;
    const auto left_error = Parser(left, a).parse();
    if (left_error != MathError::none) return {left_error};
    const auto right_error = Parser(right, b).parse();
    if (right_error != MathError::none) return {right_error};
    if (a.variable && b.variable && a.variable != b.variable)
        return {MathError::multiple_variables};

    Evaluation first, second;
    if (!a.variable) {
        first = execute(a, {});
        if (!first) return {first.error};
    }
    if (!b.variable) {
        second = execute(b, {});
        if (!second) return {second.error};
    }
    if (!a.variable && !b.variable)
        return {MathError::none, equal_values(first, second)};

    std::uint64_t state = seed ? seed : 1;
    Rational used[required_samples];
    unsigned count = 0;
    MathError excluded = MathError::insufficient_samples;
    for (unsigned i = 0; i < 240; ++i) {
        const Rational point = probe(state, i);
        if (std::find(used, used + count, point) != used + count) continue;
        if (a.variable) first = execute(a, point);
        if (b.variable) second = execute(b, point);
        if (!first || !second) {
            if (first.error == MathError::overflow || second.error == MathError::overflow)
                return {MathError::overflow, false, count};
            excluded = !first ? first.error : second.error;
            continue;
        }
        used[count++] = point;
        if (!equal_values(first, second)) return {MathError::none, false, count};
        if (count == required_samples) return {MathError::none, true, count};
    }
    return {count ? MathError::insufficient_samples : excluded, false, count};
}
} // namespace reward_core
