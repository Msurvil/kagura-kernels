#include "traj/redactor.hpp"
#include "bytes.hpp"

#include <stdexcept>
#include <utility>

namespace traj {
namespace {
unsigned pair_key(const char* p) {
    return detail::load<std::uint16_t>(p);
}

bool delimiter(unsigned char c) {
    switch (c) {
    case '"': case '\'': case ',': case ';':
    case ')': case ']': case '}': return true;
    default: return c <= 32;
    }
}
} // namespace

Redactor::Redactor(bool defaults) {
    if (defaults) {
        for (auto key : {"/home/", "/Users/", "C:\\Users\\", "sk-", "Bearer ", "token=", "api_key="})
            prefix(key);
    }
}

void Redactor::literal(std::string key, std::string replacement) {
    add({std::move(key), std::move(replacement), {}});
}

void Redactor::prefix(std::string key, std::string replacement) {
    add({std::move(key), std::move(replacement), {}, true});
}

// ASCII patterns: '?' matches one byte, classes accept ranges, '\\' quotes a
// metacharacter. Only the last atom can repeat, so no backtracking is needed.
void Redactor::pattern(std::string_view expr, std::string replacement) {
    Rule r{{}, std::move(replacement), {}};
    auto invalid = [] { throw std::invalid_argument("invalid ASCII redaction pattern"); };
    auto next = [&]() {
        if (expr.empty() || static_cast<unsigned char>(expr.front()) > 127) invalid();
        unsigned c = expr.front();
        expr.remove_prefix(1);
        return c;
    };
    while (!expr.empty()) {
        Class atom;
        unsigned c = next();
        if (c == '+') {
            if (!expr.empty() || r.pattern.empty()) invalid();
            r.repeat = true;
            break;
        }
        if (c == '?') {
            atom.set();
        } else if (c == '[') {
            while (!expr.empty() && expr.front() != ']') {
                auto lo = next();
                auto hi = lo;
                if (expr.size() >= 2 && expr[0] == '-' && expr[1] != ']') {
                    next();
                    hi = next();
                    if (hi < lo) invalid();
                }
                for (unsigned x = lo; x <= hi; ++x) atom.set(x);
            }
            if (atom.none() || next() != ']') invalid();
        } else {
            atom.set(c == '\\' ? next() : c);
        }
        r.pattern.push_back(atom);
    }
    add(std::move(r));
}

void Redactor::add(Rule rule) {
    if (rule.key.empty() && rule.pattern.empty())
        throw std::invalid_argument("empty redaction rule");
    auto accepts = [&](unsigned pos, unsigned byte) {
        if (!rule.key.empty())
            return pos >= rule.key.size() || byte == static_cast<unsigned char>(rule.key[pos]);
        return pos >= rule.pattern.size() || (byte < 128 && rule.pattern[pos][byte]);
    };
    for (unsigned i = 0; i < 256; ++i) {
        if (!accepts(0, i)) continue;
        first_[i].push_back(rules_.size());
        for (unsigned j = 0; j < 256; ++j)
            if (accepts(1, j)) pairs_[i + j * 256] = 1;
    }
    rules_.push_back(std::move(rule));
}

std::size_t Redactor::Rule::match(std::string_view text) const {
    if (!key.empty()) {
        if (!text.starts_with(key)) return 0;
        std::size_t n = key.size();
        if (prefix) while (n < text.size() && !delimiter(text[n])) ++n;
        return n;
    }
    if (text.size() < pattern.size()) return 0;
    auto accepts = [&](std::size_t i, const Class& atom) {
        auto c = static_cast<unsigned char>(text[i]);
        return c < 128 && atom[c];
    };
    std::size_t n = 0;
    for (const auto& atom : pattern) {
        if (!accepts(n, atom)) return 0;
        ++n;
    }
    if (repeat) while (n < text.size() && accepts(n, pattern.back())) ++n;
    return n;
}

std::size_t Redactor::append(std::string_view input, std::string& output) const {
    std::size_t start = 0, pos = 0, count = 0;
    if (!rules_.empty()) {
        while (pos < input.size()) {
            // Screen four possible starts at once before walking the rule lists.
            const char* p = input.data() + pos;
            if (input.size() - pos >= 5 &&
                !(pairs_[pair_key(p)] | pairs_[pair_key(p+1)] |
                  pairs_[pair_key(p+2)] | pairs_[pair_key(p+3)])) {
                pos += 4;
                continue;
            }
            std::size_t n = 0;
            for (auto i : first_[static_cast<unsigned char>(*p)]) {
                const auto& rule = rules_[i];
                n = rule.match(input.substr(pos));
                if (n) {
                    output.append(input.substr(start, pos - start));
                    output += rule.replacement;
                    start = pos + n;
                    ++count;
                    break;
                }
            }
            pos += n ? n : 1;
        }
    }
    output.append(input.substr(start));
    return count;
}
} // namespace traj
