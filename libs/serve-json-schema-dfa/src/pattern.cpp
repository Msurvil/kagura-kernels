#include "internal.hpp"

#include <map>
#include <utility>

namespace serve_json::detail {
namespace {

using Interval = std::pair<Index, Index>;
using Set = std::vector<Interval>;

Set complement(Set ranges) {
    std::sort(ranges.begin(), ranges.end());
    Set out;
    Index pos = 0;
    for (auto [lo, hi] : ranges) {
        if (pos < lo) out.emplace_back(pos, lo - 1);
        pos = std::max(pos, hi + 1);
    }
    if (pos <= top) out.emplace_back(pos, top);
    return out;
}

struct Expr {
    enum Op { chars, begin, end, sequence, choice, repeat } op;
    Set ranges;
    std::vector<Expr> parts;
    Index min{}, max{};
    explicit Expr(Op kind) : op(kind) {}
};

class Parser {
    std::u32string_view input;
    std::size_t pos{};

    bool eat(char32_t c) {
        if (pos == input.size() || input[pos] != c) return false;
        ++pos;
        return true;
    }
    char32_t take() {
        if (pos == input.size()) throw SchemaError("incomplete pattern");
        return input[pos++];
    }
    Index code(unsigned n) {
        Index result = 0;
        while (n--) {
            int v = hex_value(take());
            if (v < 0) throw SchemaError("bad pattern hex escape");
            result = result * 16 + static_cast<Index>(v);
        }
        return result;
    }
    Set character(bool in_class) {
        Index c = take();
        if (c != '\\') return {{c, c}};
        c = take();
        switch (c) {
        case 'd': case 'D': case 'w': case 'W': case 's': case 'S': {
            Set ranges;
            if (c == 'd' || c == 'D') ranges = {{'0','9'}};
            else if (c == 'w' || c == 'W')
                ranges = {{'0','9'}, {'A','Z'}, {'_', '_'}, {'a','z'}};
            else ranges = {{9,13}, {32,32}, {160,160}, {0x1680,0x1680}, {0x2000,0x200a},
                           {0x2028,0x2029}, {0x202f,0x202f}, {0x205f,0x205f},
                           {0x3000,0x3000}, {0xfeff,0xfeff}};
            return c < 'a' ? complement(ranges) : ranges;
        }
        case 'n': c = '\n'; break;
        case 'r': c = '\r'; break;
        case 't': c = '\t'; break;
        case 'f': c = '\f'; break;
        case 'v': c = '\v'; break;
        case 'b':
            if (!in_class) throw SchemaError("word boundaries are unsupported");
            c = '\b';
            break;
        case 'x': c = code(2); break;
        case 'u':
            c = code(4);
            if (c >= 0xd800 && c <= 0xdbff) {
                if (!eat('\\') || !eat('u')) throw SchemaError("expected low surrogate");
                Index low = code(4);
                if (low < 0xdc00 || low > 0xdfff) throw SchemaError("bad low surrogate");
                c = 0x10000 + (c - 0xd800) * 1024 + low - 0xdc00;
            } else if (c >= 0xdc00 && c <= 0xdfff) throw SchemaError("unpaired surrogate");
            break;
        default:
            if (std::u32string_view(U"^$\\.*+?()[]{}|/-").find(c) == std::u32string_view::npos)
                throw SchemaError("unsupported pattern escape");
        }
        return {{c,c}};
    }
    Set bracket() {
        bool negate = eat('^');
        Set result;
        while (!eat(']')) {
            Set first = character(true);
            if (pos + 1 < input.size() && input[pos + 1] != ']' && eat('-')) {
                Set last = character(true);
                if (first.size() != 1 || last.size() != 1 ||
                    first[0].first != first[0].second || last[0].first != last[0].second ||
                    first[0].first > last[0].first) throw SchemaError("bad character range");
                result.emplace_back(first[0].first, last[0].first);
            } else result.insert(result.end(), first.begin(), first.end());
        }
        return negate ? complement(result) : result;
    }
    Index count() {
        Index n = 0;
        auto start = pos;
        while (pos < input.size() && input[pos] >= '0' && input[pos] <= '9') {
            n = n * 10 + (take() - '0');
            if (n > 1024) throw SchemaError("pattern repetition exceeds 1024");
        }
        if (pos == start) throw SchemaError("missing repetition count");
        return n;
    }
    Expr atom(unsigned depth) {
        if (eat('(')) {
            if (depth >= 64) throw SchemaError("pattern nesting exceeds 64");
            if (eat('?') && !eat(':')) throw SchemaError("unsupported group");
            auto result = expression(depth + 1);
            if (!eat(')')) throw SchemaError("unclosed pattern group");
            return result;
        }
        if (eat('^')) return Expr(Expr::begin);
        if (eat('$')) return Expr(Expr::end);
        Expr result(Expr::chars);
        if (eat('.')) result.ranges = complement({{10,10}, {13,13}, {0x2028,0x2029}});
        else if (eat('[')) result.ranges = bracket();
        else {
            if (std::u32string_view(U"*+?{}]").find(input[pos]) != std::u32string_view::npos)
                throw SchemaError("unexpected pattern metacharacter");
            result.ranges = character(false);
        }
        return result;
    }
    Expr piece(unsigned depth) {
        auto item = atom(depth);
        Expr r(Expr::repeat);
        r.max = dead;
        if (eat('*')) {}
        else if (eat('+')) r.min = 1;
        else if (eat('?')) r.max = 1;
        else if (eat('{')) {
            r.min = count();
            if (!eat(',')) r.max = r.min;
            else if (pos < input.size() && input[pos] != '}') r.max = count();
            if (!eat('}') || r.min > r.max) throw SchemaError("bad repetition bounds");
        } else return item;
        if (item.op == Expr::begin || item.op == Expr::end)
            throw SchemaError("quantified assertion");
        eat('?'); // Greediness has no effect on membership.
        r.parts.push_back(std::move(item));
        return r;
    }
    Expr expression(unsigned depth) {
        Expr alternatives(Expr::choice);
        do {
            Expr seq(Expr::sequence);
            while (pos < input.size() && input[pos] != '|' && input[pos] != ')')
                seq.parts.push_back(piece(depth));
            alternatives.parts.push_back(std::move(seq));
        } while (eat('|'));
        return alternatives;
    }
public:
    explicit Parser(std::u32string_view pattern) : input(pattern) {}
    Expr parse() {
        if (input.size() > 4096) throw SchemaError("pattern exceeds 4096 characters");
        auto e = expression(0);
        if (pos != input.size()) throw SchemaError("unexpected closing parenthesis");
        return e;
    }
};

struct NfaRow {
    std::vector<Edge> edges;
    std::vector<std::pair<Expr::Op,Index>> links;
};
using Subset = std::vector<Index>;

class Compiler {
    std::vector<NfaRow> nfa;
    std::size_t budget = 16'000'000;

    void charge(std::size_t n) {
        if (n > budget) throw SchemaError("pattern too complex");
        budget -= n;
    }
    Index fresh() {
        if (nfa.size() >= 4096) throw SchemaError("pattern expansion exceeds 4096 nodes");
        nfa.emplace_back();
        return static_cast<Index>(nfa.size() - 1);
    }
    void link(Index a, Index b, Expr::Op test = Expr::sequence) {
        nfa[a].links.emplace_back(test, b);
    }
    void emit(const Expr& e, Index a, Index b) {
        charge(1 + e.ranges.size());
        switch (e.op) {
        case Expr::begin: case Expr::end: link(a, b, e.op); break;
        case Expr::chars:
            for (auto [lo, hi] : e.ranges) nfa[a].edges.push_back({lo, hi, b});
            break;
        case Expr::choice:
            for (const auto& item : e.parts) emit(item, a, b);
            break;
        case Expr::sequence:
            for (const auto& item : e.parts) {
                Index next = fresh();
                emit(item, a, next);
                a = next;
            }
            link(a, b);
            break;
        case Expr::repeat:
            for (Index i = 0; i < e.min; ++i) {
                Index next = fresh();
                emit(e.parts.front(), a, next);
                a = next;
            }
            if (e.max == dead) {
                Index loop = fresh(), back = fresh();
                link(a, loop);
                emit(e.parts.front(), loop, back);
                link(back, loop);
                a = loop;
            } else for (Index i = e.min; i < e.max; ++i) {
                link(a, b);
                Index next = fresh();
                emit(e.parts.front(), a, next);
                a = next;
            }
            link(a, b);
            break;
        }
    }
    Subset closure(const Subset& sources, bool start, bool end) {
        Subset result;
        std::vector<bool> seen(nfa.size());
        auto add = [&](Index i) {
            if (!seen[i]) { seen[i] = true; result.push_back(i); }
        };
        for (Index i : sources) add(i);
        for (std::size_t k = 0; k < result.size(); ++k) {
            const auto& links = nfa[result[k]].links;
            charge(1 + links.size());
            for (auto [kind, target] : links)
                if (kind == Expr::sequence || (kind == Expr::begin ? start : end)) add(target);
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    // Suppress edges into states from which no string can ever finish.
    static void prune(Machine& m) {
        std::vector<Subset> incoming(m.rows.size());
        Subset live;
        std::vector<bool> seen(m.rows.size());
        for (Index i = 0; i < m.rows.size(); ++i) {
            if (m.rows[i].final != dead) { live.push_back(i); seen[i] = true; }
            for (auto e : m.rows[i].edges) incoming[e.target].push_back(i);
        }
        for (std::size_t i = 0; i < live.size(); ++i)
            for (Index from : incoming[live[i]])
                if (!seen[from]) { seen[from] = true; live.push_back(from); }
        for (auto& r : m.rows)
            std::erase_if(r.edges, [&](Edge e) { return !seen[e.target]; });
        if (!seen[0]) m.rows.clear();
    }

public:
    Machine build(const Expr& root) {
        Index start = fresh(), end = fresh();
        // JSON Schema patterns search anywhere. Assertions are traversable
        // only in the initial closure or during an end-of-string check.
        nfa[start].edges.push_back({0,top,start});
        nfa[end].edges.push_back({0,top,end});
        emit(root, start, end);
        Machine m;
        std::map<Subset,Index> ids;
        std::vector<Subset> queue{closure({start}, true, false)};
        for (Index i = 0; i < queue.size(); ++i) {
            Row row;
            Subset done = closure(queue[i], i == 0, true);
            if (std::binary_search(done.begin(), done.end(), end)) row.final = 0;
            std::vector<Edge> edges;
            Subset cuts{0xd800, 0xe000};
            for (Index source : queue[i]) {
                for (auto e : nfa[source].edges) {
                    edges.push_back(e);
                    cuts.push_back(e.lo);
                    cuts.push_back(e.hi + 1);
                }
            }
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            for (std::size_t j = 1; j < cuts.size(); ++j) {
                Index lo = cuts[j-1], hi = cuts[j] - 1;
                if (lo >= 0xd800 && lo < 0xe000) continue;
                charge(edges.size());
                Subset next;
                for (auto e : edges) if (lo >= e.lo && lo <= e.hi) next.push_back(e.target);
                if (next.empty()) continue;
                auto [it, added] = ids.try_emplace(closure(next, false, false),
                                                   static_cast<Index>(queue.size()));
                if (added) {
                    if (queue.size() >= 4096) throw SchemaError("pattern exceeds 4096 DFA states");
                    queue.push_back(it->first);
                }
                Index to = it->second;
                if (!row.edges.empty() && row.edges.back().target == to && row.edges.back().hi + 1 == lo)
                    row.edges.back().hi = hi;
                else row.edges.push_back({lo, hi, to});
            }
            m.rows.push_back(std::move(row));
        }
        prune(m);
        return m;
    }
};

} // namespace

Machine pattern(std::u32string_view expression) {
    return Compiler().build(Parser(expression).parse());
}

} // namespace serve_json::detail
