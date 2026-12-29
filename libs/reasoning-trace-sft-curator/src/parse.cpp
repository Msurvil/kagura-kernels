// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <charconv>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace trace_curator {
namespace {
using View = std::string_view;
using U64 = std::uint64_t;

[[noreturn]] void invalid() {
    throw std::invalid_argument("invalid JSON or session schema");
}

void utf8(std::string& out, unsigned cp) {
    if (cp < 128) {
        out += static_cast<char>(cp);
        return;
    }
    if (cp < 2048) {
        out += static_cast<char>(0xc0 | (cp >> 6));
    } else {
        if (cp <= 0xffff) {
            out += static_cast<char>(0xe0 | (cp >> 12));
        } else {
            out += static_cast<char>(0xf0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 63));
        }
        out += static_cast<char>(0x80 | ((cp >> 6) & 63));
    }
    out += static_cast<char>(0x80 | (cp & 63));
}

// Fast path for unescaped ASCII. Subtraction may give false positives in
// adjacent lanes, so the scalar path always checks the actual byte.
bool ordinary(const char* p) {
    constexpr U64 ones = 0x0101010101010101ULL, high = ones*128;
    U64 x;
    std::memcpy(&x, p, sizeof x);
    const auto q = x ^ (ones*'"'), b = x ^ (ones*'\\');
    return ((x | (x - ones*32) | ((q-ones) & ~q) | ((b-ones) & ~b)) & high) == 0;
}

Role role_of(View v) {
    if (v == "assistant" || v == "text" || v == "response") return Role::assistant;
    if (v == "thinking" || v == "reasoning") return Role::reasoning;
    if (v == "user") return Role::user;
    if (v == "system" || v == "developer") return Role::system;
    if (v == "tool_call" || v == "tool_use") return Role::tool_call;
    if (v == "tool" || v == "tool_result") return Role::tool_result;
    invalid();
}

void assistant_text(Session& session, std::string text) {
    auto& steps = session.steps;
    View rest = text;
    auto start = rest.find("<think");
    if (start == View::npos) {
        steps.push_back({Role::assistant, std::move(text)});
        return;
    }
    while (start != View::npos) {
        const auto suffix = rest.substr(start);
        const bool longer = suffix.starts_with("<thinking>");
        if (!longer && !suffix.starts_with("<think>")) {
            start = rest.find("<think", start+6);
            continue;
        }
        if (start) steps.push_back({Role::assistant, std::string(rest.substr(0, start))});
        rest.remove_prefix(start+(longer ? 10 : 7));
        const View closing = longer ? "</thinking>" : "</think>";
        const auto end = rest.find(closing);
        steps.push_back({Role::reasoning, std::string(rest.substr(0, end))});
        if (end == View::npos) {
            session.truncated = true;
            return;
        }
        rest.remove_prefix(end+closing.size());
        start = rest.find("<think");
    }
    if (!rest.empty()) steps.push_back({Role::assistant, std::string(rest)});
}

class Parser {
    View input;
    std::size_t pos = 0;
    unsigned depth = 0;
    Session result;

    char peek() const { return pos < input.size() ? input[pos] : '\0'; }
    void ws() {
        while (peek() == ' ' || peek() == '\t' || peek() == '\r' || peek() == '\n') ++pos;
    }
    bool take(char c) {
        if (peek() != c) return false;
        ++pos;
        return true;
    }
    void need(char c) { if (!take(c)) invalid(); }
    void literal(View value) {
        if (input.substr(pos, value.size()) != value) invalid();
        pos += value.size();
    }
    unsigned hex4() {
        unsigned cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = peek();
            if (c >= '0' && c <= '9') cp = cp*16 + (c-'0');
            else if (c >= 'A' && c <= 'F') cp = cp*16 + (c-'A'+10);
            else if (c >= 'a' && c <= 'f') cp = cp*16 + (c-'a'+10);
            else invalid();
            ++pos;
        }
        return cp;
    }
    void escape(std::string* out) {
        const char c = peek();
        if (!c) invalid();
        ++pos;
        if (c == 'u') {
            unsigned cp = hex4();
            if (cp >= 0xd800 && cp <= 0xdbff) {
                literal("\\u");
                const auto low = hex4();
                if (low < 0xdc00 || low > 0xdfff) invalid();
                cp = 0x10000 + ((cp-0xd800) << 10) + low-0xdc00;
            } else if (cp >= 0xdc00 && cp <= 0xdfff) invalid();
            if (out) utf8(*out, cp);
        } else {
            constexpr View codes = "\"\\/bfnrt", decoded = "\"\\/\b\f\n\r\t";
            const auto i = codes.find(c);
            if (i == View::npos) invalid();
            if (out) *out += decoded[i];
        }
    }
    void validate_utf8(unsigned char lead) {
        if (lead < 0xc2 || lead > 0xf4) invalid();
        const auto second = static_cast<unsigned char>(peek());
        if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
            (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) invalid();
        const int count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        for (int i = 0; i < count; ++i) {
            if ((peek() & 0xc0) != 0x80) invalid();
            ++pos;
        }
    }
    void string(std::string* out) {
        need('"');
        auto start = pos;
        for (;;) {
            while (input.size()-pos >= 8 && ordinary(input.data()+pos)) pos += 8;
            const auto c = static_cast<unsigned char>(peek());
            if (c < 32) invalid();
            ++pos;
            if (c == '"' || c == '\\') {
                if (out) out->append(input.data()+start, pos-1-start);
                if (c == '"') return;
                escape(out);
                start = pos;
            } else if (c >= 128) validate_utf8(c);
        }
    }
    std::string str() {
        std::string out;
        string(&out);
        return out;
    }
    std::string nullable() {
        if (peek() != 'n') return str();
        literal("null");
        return {};
    }
    bool boolean() {
        if (peek() == 't') { literal("true"); return true; }
        literal("false");
        return false;
    }
    void digits() {
        const auto start = pos;
        while (peek() >= '0' && peek() <= '9') ++pos;
        if (pos == start) invalid();
    }
    void number() {
        take('-');
        if (!take('0')) digits();
        if (take('.')) digits();
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            digits();
        }
    }
    template<class T> T integer() {
        const auto start = pos;
        number();
        T value{};
        const auto end = input.data()+pos;
        const auto [p, ec] = std::from_chars(input.data()+start, end, value);
        if (ec != std::errc{} || p != end) invalid();
        return value;
    }
    template<class F> void container(char open, char close, F item) {
        if (++depth > 64) invalid();
        need(open);
        ws();
        if (!take(close)) {
            do {
                ws();
                item();
                ws();
            } while (take(','));
            need(close);
        }
        --depth;
    }
    template<class F> void object(F member) {
        container('{', '}', [&] {
            auto key = str();
            ws();
            need(':');
            ws();
            member(View(key));
        });
    }
    void skip() {
        switch (peek()) {
        case '"': string(nullptr); break;
        case '[': container('[', ']', [&] { skip(); }); break;
        case '{': object([&](View) { skip(); }); break;
        case 'n': literal("null"); break;
        case 'f': case 't': boolean(); break;
        default: number();
        }
    }
    std::string payload() {
        if (peek() == '"' || peek() == 'n') return nullable();
        const auto start = pos;
        skip();
        return std::string(input.substr(start, pos-start));
    }
    bool ending(View key) {
        if (key == "truncated") {
            result.truncated |= boolean();
        } else if (key == "finish_reason" || key == "stop_reason") {
            const auto why = nullable();
            result.truncated |= why == "length" || why == "max_tokens" || why == "truncated";
        } else return false;
        return true;
    }
    static void once(unsigned& fields, unsigned bit) {
        if (fields & bit) invalid();
        fields |= bit;
    }

    // Content blocks may precede the enclosing role. Collect them first, then
    // attach text blocks to their enclosing speaker.
    void message(Session& dst, bool block = false) {
        std::string role, type, thought, text, calls, name, args;
        Session parts;
        bool failed = false, outcome = false, structured = false;
        unsigned fields = 0;
        object([&](View key) {
            if (key == "role") { once(fields, 1); role = str(); }
            else if (key == "type") { once(fields, 2); type = str(); }
            else if (key == "thinking" || key == "reasoning" || key == "reasoning_content") {
                once(fields, 4);
                thought = nullable();
            } else if (key == "text" || key == "content" || key == "output" ||
                       key == "response" || key == "assistant" || key == "result" || key == "tool_result") {
                once(fields, 8);
                if (key == "assistant" || key == "response") fields |= 32;
                if (key == "tool_result") fields |= 64;
                if (peek() == '[' && key == "content" && !block) {
                    container('[', ']', [&] { message(parts, true); });
                } else {
                    structured = peek() != '"' && peek() != 'n';
                    text = payload();
                }
            } else if (key == "tool_calls" || key == "tool_call") {
                once(fields, 16);
                calls = payload();
            } else if (key == "name") name = str();
            else if (key == "arguments" || key == "input" || key == "function") args = payload();
            else if (key == "success" || key == "ok" || key == "is_error" || key == "failed") {
                outcome = true;
                failed |= boolean() == (key == "is_error" || key == "failed");
            } else if (key == "error") {
                outcome = true;
                if (peek() == 't' || peek() == 'f') failed |= boolean();
                else failed |= !payload().empty();
            } else if (key == "status") {
                const auto status = str();
                failed |= status == "error" || status == "failed" || status == "failure";
                outcome |= failed || status == "success" || status == "ok" || status == "completed";
            } else if (key == "exit_code") {
                outcome = true;
                failed |= integer<int>() != 0;
            } else if (!ending(key)) skip();
        });
        if (role.empty() && type.empty()) {
            if (fields & (4|32)) role = "assistant";
            else if (fields & 64) role = "tool_result";
            else if (fields & 16) role = "tool_call";
        }
        const auto kind = role_of(role.empty() ? type : role);
        if (structured && kind != Role::tool_result && kind != Role::tool_call) invalid();
        if (kind == Role::tool_call && (fields & 16)) {
            if (fields & 8) invalid();
            text.swap(calls);
        }
        if (fields & 4) {
            if (kind != Role::assistant && kind != Role::reasoning) invalid();
            dst.steps.push_back({Role::reasoning, std::move(thought)});
        }
        if (kind == Role::tool_call && (!name.empty() || !args.empty()))
            text = name + "\n" + args + "\n" + text;
        if (kind == Role::tool_result) {
            // Multiple text blocks from one tool invocation are one outcome.
            for (const auto& part : parts.steps) {
                if (!text.empty()) text += '\n';
                text += part.text;
                failed |= part.failed;
            }
            if (!outcome) {
                const auto at = text.find_first_not_of(" \t\r\n");
                const auto v = View(text).substr(at == View::npos ? text.size() : at);
                failed |= v.starts_with("Error:") || v.starts_with("error:") ||
                          v.starts_with("ERROR:") || v.starts_with("Traceback (most recent call last):");
            }
            dst.steps.push_back({kind, std::move(text), failed});
        } else if (!parts.steps.empty()) {
            for (auto& part : parts.steps) {
                if (part.role == Role::assistant) {
                    if (kind == Role::assistant) {
                        assistant_text(dst, std::move(part.text));
                        continue;
                    }
                    part.role = kind;
                } else if (part.role == Role::reasoning && kind != Role::assistant) invalid();
                dst.steps.push_back(std::move(part));
            }
        } else if (kind == Role::tool_call) {
            dst.steps.push_back({kind, std::move(text), failed, outcome});
        } else if (kind == Role::assistant && !block) {
            if ((fields & 8) || !(fields & (4|16))) assistant_text(dst, std::move(text));
        } else if (!text.empty()) {
            dst.steps.push_back({kind, std::move(text)});
        }
        if (!calls.empty() && calls.find_first_not_of("[] \t\r\n") != View::npos)
            dst.steps.push_back({Role::tool_call, std::move(calls)});
    }
public:
    explicit Parser(View line) : input(line) {}
    Session parse() {
        ws();
        unsigned fields = 0;
        std::string prompt, reasoning, assistant;
        const auto tag = [&](View key) {
            if (key == "repository" || key == "repo") {
                once(fields, 1);
                result.repository = nullable();
            } else if (key == "topic") {
                once(fields, 2);
                result.topic = nullable();
            } else skip();
        };
        object([&](View key) {
            if (key == "turns" || key == "messages" || key == "steps") {
                once(fields, 4);
                container('[', ']', [&] { message(result); });
            } else if (key == "tokens" || key == "token_count") {
                once(fields, 8);
                result.tokens = integer<std::uint32_t>();
                if (!result.tokens) invalid();
            } else if (key == "tags" && peek() == '{') object(tag);
            else if (key == "prompt") { once(fields, 16); prompt = nullable(); }
            else if (key == "reasoning" || key == "thinking") {
                once(fields, 32);
                reasoning = nullable();
            } else if (key == "assistant" || key == "response") {
                once(fields, 64);
                assistant = nullable();
            } else if (!ending(key)) tag(key);
        });
        ws();
        if (pos != input.size()) invalid();
        if (fields & 4) {
            if (fields & (16|32|64)) invalid();
        } else {
            if (fields & 16) result.steps.push_back({Role::user, std::move(prompt)});
            if (fields & 32) result.steps.push_back({Role::reasoning, std::move(reasoning)});
            if (fields & 64) assistant_text(result, std::move(assistant));
        }
        return std::move(result);
    }
};
} // namespace

Session parse_session(std::string_view line) { return Parser(line).parse(); }

void detail::quote(std::string& out, std::string_view text, bool escape_bytes) {
    constexpr char hex[] = "0123456789abcdef";
    out += '"';
    for (unsigned char c : text) {
        if (c < 32 || (c >= 128 && escape_bytes)) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') out += '\\';
            out += static_cast<char>(c);
        }
    }
    out += '"';
}

} // namespace trace_curator
