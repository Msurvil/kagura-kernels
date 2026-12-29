#include "traj/parser.hpp"

#include <array>
#include "bytes.hpp"

namespace traj {
namespace {
using View = std::string_view;
constexpr std::array<View, 4> roles{"user", "assistant", "tool_call", "tool_result"};

bool digit(char c) { return c >= '0' && c <= '9'; }
bool space(char c) { return c == ' ' || c == '\r' || c == '\t' || c == '\n'; }

void utf8(std::uint32_t cp, std::string& out) {
    if (cp < 128) {
        out += static_cast<char>(cp);
        return;
    }
    if (cp < 2048) {
        out += static_cast<char>(0xc0 | cp >> 6);
    } else {
        if (cp < 65536) {
            out += static_cast<char>(0xe0 | cp >> 12);
        } else {
            out += static_cast<char>(0xf0 | cp >> 18);
            out += static_cast<char>(0x80 | ((cp >> 12) & 63));
        }
        out += static_cast<char>(0x80 | ((cp >> 6) & 63));
    }
    out += static_cast<char>(0x80 | (cp & 63));
}

// Test eight bytes for control, quote, backslash or non-ASCII. Subtraction
// borrows can only flag extra lanes when some lane already needs inspection.
std::uint64_t special(const char* p) {
    auto w = detail::load<std::uint64_t>(p);
    constexpr auto ones = 0x0101010101010101ULL;
    auto quote = w ^ ('"' * ones);
    auto slash = w ^ ('\\' * ones);
    return (w | (w - 32 * ones) | (quote - ones) | (slash - ones)) & (128 * ones);
}

struct Message {
    View role, content, id;
    bool failed{};
};

struct Cursor {
    const char* p;
    const char* end;
    std::deque<std::string>& storage;

    char peek() const { return p == end ? '\0' : *p; }
    bool take(char c) {
        if (peek() != c) return false;
        ++p;
        return true;
    }
    void ws() {
        while (space(peek())) ++p;
    }
    bool literal(View s) {
        if (View(p, end - p).starts_with(s)) {
            p += s.size();
            return true;
        }
        return false;
    }
    bool hex4(std::uint32_t& cp) {
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            char c = peek();
            cp *= 16;
            if (digit(c)) cp += c - '0';
            else if (c >= 'A' && c <= 'F') cp += c - 'A' + 10;
            else if (c >= 'a' && c <= 'f') cp += c - 'a' + 10;
            else return false;
            ++p;
        }
        return true;
    }
    bool escape(std::string* out) {
        if (p == end) return false;
        char c = *p++;
        switch (c) {
        case '"': case '\\': case '/': break;
        case 'b': c = '\b'; break;
        case 'f': c = '\f'; break;
        case 'n': c = '\n'; break;
        case 'r': c = '\r'; break;
        case 't': c = '\t'; break;
        case 'u': {
            std::uint32_t cp;
            if (!hex4(cp)) return false;
            if (cp >= 0xd800 && cp < 0xdc00) {
                std::uint32_t lo;
                if (!literal("\\u") || !hex4(lo) || lo < 0xdc00 || lo >= 0xe000) return false;
                cp = 65536 + ((cp - 0xd800) << 10) + lo - 0xdc00;
            } else if (cp >= 0xdc00 && cp < 0xe000) return false;
            if (out) utf8(cp, *out);
            return true;
        }
        default: return false;
        }
        if (out) *out += c;
        return true;
    }
    bool multibyte(unsigned char c) {
        if (c < 0xc2 || c > 0xf4) return false;
        int extra = 1 + (c >= 0xe0) + (c >= 0xf0);
        if (end - p < extra) return false;
        auto second = static_cast<unsigned char>(*p);
        if ((c == 0xe0 && second < 0xa0) || (c == 0xed && second >= 0xa0) ||
            (c == 0xf0 && second < 0x90) || (c == 0xf4 && second >= 0x90)) return false;
        while (extra--) if ((*p++ & 0xc0) != 0x80) return false;
        return true;
    }
    bool string(View* value) {
        if (!take('"')) return false;
        const char* start = p;
        std::string* out = nullptr;
        while (p < end) {
            while (end - p >= 8) {
                if (auto mask = special(p)) {
                    p += std::countr_zero(mask) / 8;
                    break;
                }
                p += 8;
            }
            if (p == end) break;
            unsigned char c = *p++;
            if (c == '"') {
                if (out) out->append(start, p - 1 - start);
                if (value) *value = out ? View(*out) : View(start, p - 1 - start);
                return true;
            }
            if (c == '\\') {
                if (value) {
                    if (!out) out = &storage.emplace_back();
                    out->append(start, p - 1 - start);
                }
                if (!escape(out)) return false;
                start = p;
            } else if (c < 32 || (c >= 128 && !multibyte(c))) return false;
        }
        return false;
    }
    bool number() {
        take('-');
        if (!take('0')) {
            if (!digit(peek())) return false;
            while (digit(peek())) ++p;
        }
        if (take('.')) {
            if (!digit(peek())) return false;
            while (digit(peek())) ++p;
        }
        if (take('e') || take('E')) {
            if (!take('-')) take('+');
            if (!digit(peek())) return false;
            while (digit(peek())) ++p;
        }
        return true;
    }
    bool skip(int depth = 0) {
        if (depth >= 64) return false;
        switch (peek()) {
        case '"': return string(nullptr);
        case 't': return literal("true");
        case 'f': return literal("false");
        case 'n': return literal("null");
        case '{': case '[': {
            bool object = *p++ == '{';
            char close = object ? '}' : ']';
            ws();
            if (take(close)) return true;
            do {
                ws();
                if (object) {
                    if (!string(nullptr)) return false;
                    ws();
                    if (!take(':')) return false;
                    ws();
                }
                if (!skip(depth + 1)) return false;
                ws();
            } while (take(','));
            return take(close);
        }
        default: return number();
        }
    }
    bool key(View& k) {
        ws();
        if (!string(&k)) return false;
        ws();
        if (!take(':')) return false;
        ws();
        return true;
    }
    bool metadata(View k, bool& failed) {
        if (k == "error" || k == "is_error" || k == "truncated") {
            if (!literal("null") && !literal("false")) {
                failed = true;
                if (!skip()) return false;
            }
        } else if (k == "success" || k == "ok") {
            if (!literal("true")) {
                failed = true;
                if (!skip()) return false;
            }
        } else if (k == "status" || k == "finish_reason") {
            View status;
            if (!string(&status)) return false;
            if (status == "failed" || status == "error" || status == "cancelled" ||
                status == "timeout" || status == "incomplete" || status == "length" ||
                status == "truncated") failed = true;
        } else if (k == "exit_code") {
            if (!take('0')) {
                failed = true;
                if (!skip()) return false;
            }
        } else if (!skip()) return false;
        return true;
    }
    bool message(Message& m) {
        if (!take('{')) return false;
        unsigned seen = 0;
        auto field = [&](unsigned bit, View& v) {
            if (seen & bit) return false;
            seen |= bit;
            return string(&v);
        };
        do {
            View k;
            if (!key(k)) return false;
            if (k == "role") {
                if (!field(1, m.role)) return false;
            } else if (k == "content") {
                if (!field(2, m.content)) return false;
            } else if (k == "id" || k == "tool_call_id" || k == "call_id") {
                if (!field(4, m.id) || m.id.empty()) return false;
            } else if (!metadata(k, m.failed)) return false;
            ws();
        } while (take(','));
        return take('}') && (seen & 3) == 3;
    }
};

struct Chain {
    enum State { start, reply, answered, pending } state = start;
    View call_id;
    std::size_t bytes{};
    bool blank{}, failed{};

    bool push(const Message& m, Role r) {
        failed |= m.failed;
        View text = m.content;
        while (!text.empty() && space(text.front())) text.remove_prefix(1);
        while (!text.empty() && space(text.back())) text.remove_suffix(1);
        bytes += text.size();
        blank |= text.empty();
        switch (r) {
        case Role::user:
            if (state != start && state != answered) return false;
            state = reply;
            break;
        case Role::assistant:
            if (state != reply && state != answered) return false;
            state = answered;
            break;
        case Role::tool_call:
            if (state != reply && state != answered) return false;
            state = pending;
            call_id = m.id;
            break;
        case Role::tool_result:
            if (state != pending || call_id != m.id) return false;
            state = reply;
            break;
        }
        return true;
    }
};
} // namespace

std::string_view role_name(Role r) { return roles.at(static_cast<unsigned>(r)); }

Reject Parser::parse(View line, const Limits& limits) {
    turns_.clear();
    scratch_.clear();
    if (line.empty()) return Reject::malformed;
    if (line.size() > limits.line_bytes) return Reject::oversized;
    Cursor c{line.data(), line.data() + line.size(), scratch_};
    c.ws();
    if (!c.take('{')) return Reject::malformed;
    Chain chain;
    bool found = false, complete = true;
    do {
        View key;
        if (!c.key(key)) return Reject::malformed;
        if (key == "messages" || key == "turns") {
            if (found || !c.take('[')) return Reject::malformed;
            found = true;
            c.ws();
            if (!c.take(']')) {
                do {
                    if (turns_.size() == limits.max_turns) return Reject::oversized;
                    c.ws();
                    Message m;
                    if (!c.message(m)) return Reject::malformed;
                    std::size_t i = 0;
                    while (i < roles.size() && m.role != roles[i]) ++i;
                    if (i == roles.size()) return Reject::malformed;
                    auto role = static_cast<Role>(i);
                    complete &= chain.push(m, role);
                    turns_.push_back({role, m.content});
                    c.ws();
                } while (c.take(','));
                if (!c.take(']')) return Reject::malformed;
            }
        } else if (!c.metadata(key, chain.failed)) return Reject::malformed;
        c.ws();
    } while (c.take(','));
    if (!found || !c.take('}')) return Reject::malformed;
    c.ws();
    if (c.p != c.end) return Reject::malformed;
    if (chain.failed) return Reject::failed;
    if (chain.blank || turns_.size() < limits.min_turns || chain.bytes < limits.min_bytes)
        return Reject::too_short;
    if (!complete || chain.state != Chain::answered) return Reject::incomplete;
    return Reject::none;
}
} // namespace traj
