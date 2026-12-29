// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <unordered_map>
#include <utility>

namespace gbnf {

GrammarError::GrammarError(std::size_t line, std::size_t column, const std::string& message)
    : std::runtime_error("line " + std::to_string(line) + ", column " +
                         std::to_string(column) + ": " + message),
      line_(line), column_(column) {}

namespace {

using detail::ByteSet;
using detail::Index;
using detail::Op;
using detail::Program;
using detail::checked_index;

constexpr Index missing = std::numeric_limits<Index>::max();
constexpr unsigned max_group_depth = 128;

struct Location {
    std::size_t line = 1;
    std::size_t column = 1;

    [[noreturn]] void fail(const std::string& message) const {
        throw GrammarError(line, column, message);
    }
};

enum class Kind { bytes, ref, sequence, choice, optional, star, plus };

struct Node {
    Kind kind;
    Location where;
    std::vector<Index> children{};
    Index rule = missing;
    ByteSet bytes{};
};

struct Rule {
    std::string name;
    Location first;
    Location definition{};
    Index body = missing;
};

bool name_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool name_char(char c) {
    return name_start(c) || (c >= '0' && c <= '9') || c == '-';
}

class Compiler {
public:
    explicit Compiler(std::string_view source) : source_(source) {}
    std::shared_ptr<const Program> compile(CompileOptions options);

private:
    std::string_view source_;
    std::size_t pos_ = 0;
    Location here_;
    bool new_line_ = false;
    std::unordered_map<std::string, Index> names_;
    std::vector<Rule> rules_;
    std::vector<Node> nodes_;

    char peek(std::size_t n = 0) const {
        return n < source_.size() - pos_ ? source_[pos_ + n] : '\0';
    }

    char take() {
        ++here_.column;
        return source_[pos_++];
    }

    bool eat(char c) {
        if (peek() != c) return false;
        take();
        return true;
    }

    void horizontal_space() {
        while (peek() == ' ' || peek() == '\t') take();
    }

    void skip() {
        new_line_ = false;
        for (;;) {
            horizontal_space();
            if (eat('#')) {
                while (pos_ < source_.size() && peek() != '\n' && peek() != '\r') take();
            }
            if (eat('\r')) {
                eat('\n');
            } else if (!eat('\n')) {
                return;
            }
            ++here_.line;
            here_.column = 1;
            new_line_ = true;
        }
    }

    // Newlines also separate concatenated terms. A declaration at the start
    // of a line ends a top-level expression.
    bool declaration_ahead() const {
        if (!new_line_ || !name_start(peek())) return false;
        std::size_t i = 1;
        while (name_char(peek(i))) ++i;
        while (peek(i) == ' ' || peek(i) == '\t') ++i;
        return source_.substr(pos_ + i).starts_with("::=");
    }

    Index name() {
        const auto begin = pos_;
        const auto where = here_;
        if (!name_start(peek())) here_.fail("expected a rule name");
        while (name_char(peek())) take();
        std::string key(source_.substr(begin, pos_ - begin));
        auto [it, added] = names_.try_emplace(key, checked_index(rules_.size()));
        if (added) rules_.push_back({std::move(key), where});
        return it->second;
    }

    Index add(Node node) {
        const auto id = checked_index(nodes_.size());
        nodes_.push_back(std::move(node));
        return id;
    }

    Index combine(Node node) {
        if (node.children.size() == 1) return node.children.front();
        return add(std::move(node));
    }

    unsigned hex_digit() {
        const char c = peek();
        if (c >= '0' && c <= '9') return static_cast<unsigned>(take() - '0');
        if (c >= 'a' && c <= 'f') return static_cast<unsigned>(take() - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<unsigned>(take() - 'A' + 10);
        here_.fail("expected hexadecimal digit in byte escape");
    }

    unsigned read_byte() {
        if (!eat('\\')) return static_cast<unsigned char>(take());
        const auto where = here_;
        if (pos_ == source_.size()) where.fail("incomplete escape");
        const char c = take();
        switch (c) {
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'b': return '\b';
        case 'f': return '\f';
        case '\\': case '"': case '[': case ']': case '-': case '^': case '/':
            return static_cast<unsigned char>(c);
        case 'x': {
            const unsigned hi = hex_digit();
            return hi * 16 + hex_digit();
        }
        default: where.fail("unknown escape");
        }
    }

    void check_terminated(const char* message) const {
        if (pos_ == source_.size() || peek() == '\n' || peek() == '\r') here_.fail(message);
    }

    Index character_class(Location where) {
        Node node{Kind::bytes, where};
        const bool negate = eat('^');
        if (peek() == ']') where.fail("empty character class");
        while (!eat(']')) {
            check_terminated("unterminated character class");
            const auto start = here_;
            const unsigned lo = read_byte();
            unsigned hi = lo;
            if (peek() == '-' && peek(1) != ']') {
                take();
                check_terminated("unterminated character range");
                hi = read_byte();
                if (hi < lo) start.fail("descending character range");
            }
            for (unsigned c = lo; c <= hi; ++c) node.bytes.set(c);
        }
        if (negate) node.bytes.flip();
        if (node.bytes.none()) where.fail("character class matches no bytes");
        return add(std::move(node));
    }

    Index atom(unsigned depth) {
        const auto where = here_;
        if (eat('"')) {
            Node literal{Kind::sequence, where};
            while (!eat('"')) {
                check_terminated("unterminated string literal");
                Node byte{Kind::bytes, here_};
                byte.bytes.set(read_byte());
                literal.children.push_back(add(std::move(byte)));
            }
            return combine(std::move(literal));
        }
        if (eat('[')) return character_class(where);
        if (eat('(')) {
            if (depth == max_group_depth) where.fail("group nesting limit exceeded");
            skip();
            const auto id = expression(depth + 1);
            if (!eat(')')) here_.fail("expected ')'");
            return id;
        }
        if (name_start(peek())) return add({Kind::ref, where, {}, name()});
        here_.fail("expected a literal, character class, rule name or group");
    }

    Index expression(unsigned depth) {
        Node choice{Kind::choice, here_};
        for (;;) {
            Node seq{Kind::sequence, here_};
            while (pos_ < source_.size() && peek() != '|' && peek() != ')' &&
                   !(depth == 0 && declaration_ahead())) {
                Index term = atom(depth);
                skip();
                const auto where = here_;
                if (peek() == '*' || peek() == '+' || peek() == '?') {
                    const char suffix = take();
                    const Kind kind = suffix == '*' ? Kind::star
                                    : suffix == '+' ? Kind::plus : Kind::optional;
                    term = add({kind, where, {term}});
                    skip();
                }
                seq.children.push_back(term);
            }
            if (seq.children.empty()) here_.fail("empty alternative (use \"\" for epsilon)");
            choice.children.push_back(combine(std::move(seq)));
            if (!eat('|')) break;
            skip();
        }
        return combine(std::move(choice));
    }

    std::vector<bool> derivable(bool empty_only) const;
    void validate() const;
    Index emit(Program& program, Index id, Index next) const;
};

std::shared_ptr<const Program> Compiler::compile(CompileOptions options) {
    skip();
    while (pos_ < source_.size()) {
        const auto where = here_;
        const Index id = name();
        if (rules_[id].body != missing) where.fail("duplicate rule '" + rules_[id].name + "'");
        rules_[id].definition = where;
        horizontal_space();
        if (!source_.substr(pos_).starts_with("::=")) here_.fail("expected '::='");
        pos_ += 3;
        here_.column += 3;
        skip();
        const Index body = expression(0);
        rules_[id].body = body;
        if (pos_ != source_.size() && !declaration_ahead()) here_.fail("unexpected input");
    }
    for (const auto& rule : rules_) {
        if (rule.body == missing) rule.first.fail("undefined rule '" + rule.name + "'");
    }
    if (!names_.contains("root")) Location{}.fail("missing 'root' rule");
    validate();

    auto program = std::make_shared<Program>();
    program->max_depth = options.max_stack_depth;
    for (const auto& rule : rules_) program->entries.push_back(emit(*program, rule.body, 0));
    program->root = program->entries[names_.at("root")];
    return program;
}

// Least fixed point for either epsilon or any finite byte string. A sequence
// waits for every child, an alternative needs just one. Each edge fires once.
std::vector<bool> Compiler::derivable(bool empty_only) const {
    std::vector<std::vector<Index>> users(nodes_.size());
    std::vector<std::size_t> needed(nodes_.size(), 1);
    std::vector<Index> ready;
    for (Index i = 0; i < nodes_.size(); ++i) {
        const auto& node = nodes_[i];
        switch (node.kind) {
        case Kind::bytes:
            if (!empty_only) needed[i] = 0;
            break;
        case Kind::star:
        case Kind::optional:
            needed[i] = 0;
            break;
        case Kind::ref:
            users[rules_[node.rule].body].push_back(i);
            break;
        case Kind::sequence:
            needed[i] = node.children.size();
            [[fallthrough]];
        case Kind::choice:
        case Kind::plus:
            for (auto child : node.children) users[child].push_back(i);
            break;
        }
        if (needed[i] == 0) ready.push_back(i);
    }
    while (!ready.empty()) {
        const auto id = ready.back();
        ready.pop_back();
        for (auto user : users[id]) {
            if (needed[user] && --needed[user] == 0) ready.push_back(user);
        }
    }
    std::vector<bool> result;
    result.reserve(nodes_.size());
    for (auto count : needed) result.push_back(count == 0);
    return result;
}

void Compiler::validate() const {
    const auto nullable = derivable(true);
    for (const auto& node : nodes_) {
        if ((node.kind == Kind::star || node.kind == Kind::plus) &&
            nullable[node.children.front()]) {
            node.where.fail("repetition can match the empty string");
        }
    }

    // Follow only references reachable before the first byte. A cycle in
    // this graph is left recursion, including through a nullable prefix.
    std::vector<std::vector<Index>> leading(rules_.size());
    std::vector<Index> pending;
    for (Index i = 0; i < rules_.size(); ++i) {
        pending.push_back(rules_[i].body);
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            const auto& node = nodes_[id];
            if (node.kind == Kind::ref) leading[i].push_back(id);
            for (auto child : node.children) {
                pending.push_back(child);
                if (node.kind == Kind::sequence && !nullable[child]) break;
            }
        }
    }
    enum class Mark { unseen, active, done };
    std::vector<Mark> marks(rules_.size());
    std::vector<Index> path;
    for (Index i = 0; i < rules_.size(); ++i) {
        if (marks[i] == Mark::done) continue;
        path.push_back(i);
        while (!path.empty()) {
            const auto rule = path.back();
            marks[rule] = Mark::active;
            auto& edges = leading[rule];
            if (edges.empty()) {
                marks[rule] = Mark::done;
                path.pop_back();
                continue;
            }
            const auto& ref = nodes_[edges.back()];
            edges.pop_back();
            if (marks[ref.rule] == Mark::active) {
                ref.where.fail("left recursion through '" + rules_[ref.rule].name + "'");
            }
            if (marks[ref.rule] == Mark::unseen) path.push_back(ref.rule);
        }
    }

    const auto productive = derivable(false);
    for (const auto& rule : rules_) {
        if (!productive[rule.body]) {
            rule.definition.fail("rule '" + rule.name + "' has no finite derivation");
        }
    }
}

// Thread each expression directly to its continuation. The only native
// recursion is through bounded syntactic nesting, never through rule calls.
Index Compiler::emit(Program& program, Index id, Index next) const {
    auto append = [&](Op op, Index arg, Index after) {
        const auto pc = checked_index(program.code.size());
        program.code.push_back({op, arg, after});
        return pc;
    };
    const auto& node = nodes_[id];
    const auto& parts = node.children;
    switch (node.kind) {
    case Kind::bytes: {
        const auto set = checked_index(program.sets.size());
        program.sets.push_back(node.bytes);
        return append(Op::match, set, next);
    }
    case Kind::ref:
        return append(Op::call, node.rule, next);
    case Kind::sequence:
        for (auto it = parts.rbegin(); it != parts.rend(); ++it) next = emit(program, *it, next);
        return next;
    case Kind::choice: {
        auto pc = emit(program, parts.front(), next);
        for (std::size_t i = 1; i < parts.size(); ++i) {
            pc = append(Op::split, emit(program, parts[i], next), pc);
        }
        return pc;
    }
    case Kind::optional:
        return append(Op::split, emit(program, parts.front(), next), next);
    case Kind::star:
    case Kind::plus: {
        const auto loop = append(Op::split, 0, next);
        const auto body = emit(program, parts.front(), loop);
        program.code[loop].arg = body;
        return node.kind == Kind::star ? loop : body;
    }
    }
    throw std::logic_error("unknown grammar node");
}

} // namespace

Grammar::Grammar(std::shared_ptr<const detail::Program> program) : program_(std::move(program)) {}

Grammar Grammar::compile(std::string_view source, CompileOptions options) {
    return Grammar(Compiler(source).compile(options));
}

} // namespace gbnf
