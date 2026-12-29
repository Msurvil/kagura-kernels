// SPDX-License-Identifier: MIT
#include "lexer.hpp"

#include <algorithm>
#include <charconv>

namespace chat_template::detail {
namespace {

Value number(const Token& token) {
    const char* first = token.text.data();
    const char* last = first + token.text.size();
    auto parse = [=](auto value) -> Value {
        const auto result = std::from_chars(first, last, value);
        if (result.ec != std::errc{} || result.ptr != last)
            fail(ErrorCode::value_error, token.at, "invalid or out-of-range number");
        return value;
    };
    if (token.text.find_first_of(".eE") != std::string_view::npos) return parse(0.0);
    return parse(Integer{});
}

std::string unquote(const Token& token) {
    auto s = token.text.substr(1, token.text.size() - 2);
    std::string result;
    auto hex = [&] (unsigned digits) {
        unsigned n = 0;
        for (unsigned i = 0; i < digits; ++i) {
            if (s.empty()) fail(ErrorCode::syntax_error, token.at, "short hex escape");
            const char c = s.front();
            s.remove_prefix(1);
            n *= 16;
            if ('0' <= c && c <= '9') n += static_cast<unsigned>(c - '0');
            else if ('a' <= c && c <= 'f') n += static_cast<unsigned>(c - 'a' + 10);
            else if ('A' <= c && c <= 'F') n += static_cast<unsigned>(c - 'A' + 10);
            else fail(ErrorCode::syntax_error, token.at, "bad hex escape");
        }
        return n;
    };
    while (!s.empty()) {
        const char c = s.front();
        s.remove_prefix(1);
        if (c != '\\') {
            result += c;
            continue;
        }
        const char escape = s.front();
        s.remove_prefix(1);
        switch (escape) {
        case 'n': result += '\n'; break;
        case 'r': result += '\r'; break;
        case 't': result += '\t'; break;
        case 'b': result += '\b'; break;
        case 'f': result += '\f'; break;
        case 'v': result += '\v'; break;
        case '\\': case '"': case '\'': case '/': result += escape; break;
        case 'x': case 'u': case 'U': {
            const unsigned n = hex(escape == 'x' ? 2U : escape == 'u' ? 4U : 8U);
            if (n > 0x10ffff || (n >= 0xd800 && n <= 0xdfff))
                fail(ErrorCode::value_error, token.at, "invalid Unicode scalar");
            auto byte = [&](unsigned b) { result += static_cast<char>(b); };
            if (n < 128) byte(n);
            else {
                if (n < 0x800) byte(0xc0 | (n >> 6));
                else {
                    if (n < 0x10000) byte(0xe0 | (n >> 12));
                    else {
                        byte(0xf0 | (n >> 18));
                        byte(0x80 | ((n >> 12) & 63));
                    }
                    byte(0x80 | ((n >> 6) & 63));
                }
                byte(0x80 | (n & 63));
            }
            break;
        }
        default: result += '\\'; result += escape; break;
        }
    }
    return result;
}

class Compiler {
    Lexer lexer_;
    Token current_{};
    Program program_;
    std::size_t nodes_ = 0;

    void count(Location at) {
        if (++nodes_ > 65'536) fail(ErrorCode::source_limit, at, "too many syntax nodes");
    }
    static void check_depth(std::size_t depth, Location at) {
        if (depth > hard_depth) fail(ErrorCode::depth_limit, at, "template nesting limit");
    }
    void advance() { current_ = lexer_.token(); }
    bool accept(std::string_view s) {
        if (current_.text != s) return false;
        advance();
        return true;
    }
    void expect(std::string_view s) {
        if (!accept(s)) fail(ErrorCode::syntax_error, current_.at, "expected " + std::string(s));
    }
    Token name() {
        const Token token = current_;
        if (token.kind != TokenKind::name)
            fail(ErrorCode::syntax_error, token.at, "expected identifier");
        advance();
        return token;
    }
    void finish() const {
        if (current_.kind != TokenKind::end)
            fail(ErrorCode::syntax_error, current_.at, "expected end of tag");
    }
    Id emit(Op op, Location at, std::vector<Id> args = {}, Value data = {}) {
        count(at);
        std::size_t height = 1;
        for (Id id : args) height = std::max(height, program_.expressions[id].height + 1);
        check_depth(height, at);
        program_.expressions.push_back({op, at, std::move(data), std::move(args), height});
        return program_.expressions.size() - 1;
    }
    Id literal(Location at, Value value) { return emit(Op::literal, at, {}, std::move(value)); }

    // A dictionary and a namespace both store alternating key and value expressions.
    Id container(Op op, Location at, std::size_t depth) {
        const auto close = op == Op::array ? "]" : op == Op::object ? "}" : ")";
        std::vector<Id> args;
        while (!accept(close)) {
            if (op == Op::ns) {
                const Token key = name();
                args.push_back(literal(key.at, key.text));
                expect("=");
            } else if (op == Op::object) {
                args.push_back(expression(depth + 1));
                expect(":");
            }
            args.push_back(expression(depth + 1));
            if (!accept(",")) {
                expect(close);
                break;
            }
        }
        return emit(op, at, std::move(args));
    }

    Id primary(std::size_t depth) {
        const Token token = current_;
        const auto at = token.at;
        if (accept("(")) {
            Id id = expression(depth + 1);
            expect(")");
            return id;
        }
        if (accept("[")) return container(Op::array, at, depth);
        if (accept("{")) return container(Op::object, at, depth);
        if (accept("not")) return emit(Op::logical_not, at, {expression(depth + 1, 3)});
        if (accept("-")) {
            if (accept("9223372036854775808")) return literal(at, (std::numeric_limits<Integer>::min)());
            return emit(Op::negative, at, {expression(depth + 1, 7)});
        }
        if (accept("+")) return emit(Op::positive, at, {expression(depth + 1, 7)});
        if (accept("true") || accept("True")) return literal(at, true);
        if (accept("false") || accept("False")) return literal(at, false);
        if (accept("none") || accept("None") || accept("null")) return literal(at, nullptr);
        if (token.kind == TokenKind::number) {
            advance();
            return literal(at, number(token));
        }
        if (token.kind == TokenKind::string) {
            advance();
            return literal(at, unquote(token));
        }
        if (token.kind == TokenKind::name) {
            advance();
            if (current_.text == "(") {
                if (token.text != "namespace")
                    fail(ErrorCode::unsupported, at, "only namespace() may be called");
                advance();
                return container(Op::ns, at, depth);
            }
            if (token.text == "loop") program_.uses_loop = true;
            return emit(Op::variable, at, {}, token.text);
        }
        fail(ErrorCode::syntax_error, at, "expected expression");
    }

    Id postfix(Id id, std::size_t depth, bool allow_filters) {
        for (;;) {
            const auto at = current_.at;
            if (accept("[")) {
                const Id key = expression(depth + 1);
                expect("]");
                id = emit(Op::item, at, {id, key});
                continue;
            }
            const bool filter = allow_filters && accept("|");
            if (!filter && !accept(".")) return id;
            const auto method = name();
            const auto s = method.text;
            if (!filter && current_.text != "(") {
                id = emit(Op::item, at, {id, literal(method.at, s)});
                continue;
            }
            std::size_t min_args = 0, max_args = 0;
            if (s == "startswith" || s == "endswith") min_args = max_args = 1;
            else if (s == "split") max_args = 1;
            else if (s == "default") max_args = 2;
            else if (s != "lower" && s != "upper" && s != "trim" && s != "length" && s != "tojson")
                fail(ErrorCode::unsupported, method.at, "unsupported method or filter");
            std::vector<Id> args{id};
            if (accept("(")) {
                while (!accept(")")) {
                    args.push_back(expression(depth + 1));
                    if (!accept(",")) {
                        expect(")");
                        break;
                    }
                }
            }
            if (args.size() - 1 < min_args || args.size() - 1 > max_args)
                fail(ErrorCode::syntax_error, method.at, "wrong argument count");
            id = emit(Op::call, method.at, std::move(args), s);
        }
    }

    static unsigned precedence(std::string_view s) {
        if (s == "or") return 1;
        if (s == "and") return 2;
        if (s == "==" || s == "!=" || s == "<" || s == ">" || s == "<=" || s == ">=" ||
            s == "in" || s == "not") return 4;
        if (s == "+") return 5;
        if (s == "~") return 6;
        return 0;
    }

    Id comparisons(Id first, std::size_t depth) {
        const Location start = current_.at;
        std::vector<Id> chain{first};
        do {
            const Token token = current_;
            advance();
            const auto s = token.text;
            if (s == "not") expect("in");
            const Op op = s == "==" ? Op::equal : s == "!=" ? Op::unequal :
                          s == "<" ? Op::less : s == "<=" ? Op::less_equal :
                          s == ">" ? Op::greater : s == ">=" ? Op::greater_equal :
                          s == "in" ? Op::in : Op::not_in;
            chain.push_back(emit(op, token.at, {expression(depth + 1, 5)}));
        } while (precedence(current_.text) == 4);
        return emit(Op::compare, start, std::move(chain));
    }

    Id expression(std::size_t depth = 1, unsigned minimum = 0) {
        check_depth(depth, current_.at);
        // Unary signs bind before filters, but after attribute and item access.
        Id left = postfix(primary(depth), depth, minimum < 7);
        for (;;) {
            const auto p = precedence(current_.text);
            if (p == 0 || p < minimum) break;
            if (p == 4) {
                left = comparisons(left, depth);
                continue;
            }
            const auto at = current_.at;
            advance();
            const auto op = p == 1 ? Op::logical_or : p == 2 ? Op::logical_and :
                            p == 5 ? Op::add : Op::concat;
            left = emit(op, at, {left, expression(depth + 1, p + 1)});
        }
        const auto at = current_.at;
        if (minimum == 0 && accept("if")) {
            Id condition = expression(depth + 1, 1);
            expect("else");
            left = emit(Op::select, at, {condition, left, expression(depth + 1)});
        }
        return left;
    }

    Node branch(std::size_t depth, bool condition) {
        Node result(Kind::branch, current_.at);
        advance();
        if (condition) result.expr = expression();
        finish();
        result.body = sequence(depth + 1);
        return result;
    }

    Node control(std::size_t depth, Location at) {
        check_depth(depth + 1, at);
        const bool loop = current_.text == "for";
        Node result(loop ? Kind::loop : Kind::conditional, at);
        if (loop) {
            advance();
            const auto var = name();
            if (var.text == "loop")
                fail(ErrorCode::syntax_error, var.at, "reserved loop variable");
            result.name = var.text;
            expect("in");
            result.expr = expression();
            finish();
            Node body(Kind::branch, at);
            body.body = sequence(depth + 1);
            result.body.push_back(std::move(body));
        } else {
            do {
                result.body.push_back(branch(depth, true));
            } while (current_.text == "elif");
        }
        if (current_.text == "else") result.body.push_back(branch(depth, false));
        expect(loop ? "endfor" : "endif");
        finish();
        return result;
    }

    // Leave the first token of a closing tag for the enclosing block.
    std::vector<Node> sequence(std::size_t depth) {
        std::vector<Node> nodes;
        for (;;) {
            const auto part = lexer_.segment();
            if (part.kind == SegmentKind::end) {
                current_ = {TokenKind::end, part.at, {}};
                return nodes;
            }
            count(part.at);
            if (part.kind == SegmentKind::text) {
                nodes.emplace_back(Kind::text, part.at);
                nodes.back().name = part.text;
                continue;
            }
            advance();
            if (part.kind == SegmentKind::output) {
                nodes.emplace_back(Kind::output, part.at);
                nodes.back().expr = expression();
                finish();
                continue;
            }
            const auto keyword = current_.text;
            if (keyword == "endif" || keyword == "elif" || keyword == "else" || keyword == "endfor")
                return nodes;
            if (accept("set")) {
                Node node(Kind::assign, part.at);
                node.name = name().text;
                if (node.name == "loop") program_.uses_loop = true;
                if (accept(".")) node.member = name().text;
                expect("=");
                node.expr = expression();
                finish();
                nodes.push_back(std::move(node));
            } else if (keyword == "if" || keyword == "for") {
                nodes.push_back(control(depth, part.at));
            } else {
                fail(current_.kind == TokenKind::name ? ErrorCode::unsupported : ErrorCode::syntax_error,
                     current_.at, "expected if, for or set");
            }
        }
    }

public:
    explicit Compiler(std::string_view source) : lexer_(source) {}
    Program compile() {
        program_.body = sequence(0);
        if (current_.kind != TokenKind::end)
            fail(ErrorCode::syntax_error, current_.at, "unexpected block terminator");
        return std::move(program_);
    }
};

} // namespace
} // namespace chat_template::detail

namespace chat_template {

Template Template::compile(std::string_view source) {
    if (source.size() > 1'048'576)
        detail::fail(ErrorCode::source_limit, {}, "template exceeds 1 MiB");
    return Template(std::make_shared<const detail::Program>(detail::Compiler(source).compile()));
}

} // namespace chat_template
