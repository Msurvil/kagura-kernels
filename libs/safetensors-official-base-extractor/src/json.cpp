#include "json.hpp"

#include <charconv>
#include <istream>
#include <stdexcept>
#include <utility>

namespace base_extractor::detail {
namespace {

[[noreturn]] void invalid(const std::string& what) {
    throw std::runtime_error("invalid JSON: " + what);
}

void utf8(std::string& out, unsigned code) {
    if (code < 0x80) {
        out += static_cast<char>(code);
        return;
    }
    int shift = code < 0x800 ? 6 : code < 0x10000 ? 12 : 18;
    const unsigned marker = shift == 6 ? 0xc0 : shift == 12 ? 0xe0 : 0xf0;
    out += static_cast<char>(marker | (code >> shift));
    while (shift > 0) {
        shift -= 6;
        out += static_cast<char>(0x80 | ((code >> shift) & 63));
    }
}

class Reader {
public:
    Reader(std::istream& input, std::uint64_t length) : buf_(*input.rdbuf()), remaining_(length) {}

    Json parse() {
        auto result = value(0);
        space();
        if (remaining_) invalid("trailing bytes");
        return result;
    }

private:
    std::streambuf& buf_;
    std::uint64_t remaining_;

    int peek() const { return remaining_ ? buf_.sgetc() : -1; }
    int get() {
        if (!remaining_) invalid("unexpected end");
        --remaining_;
        const int ch = buf_.sbumpc();
        if (ch < 0) invalid("short read");
        return ch;
    }
    bool take(char c) {
        if (peek() != c) return false;
        get();
        return true;
    }
    void expect(char c) {
        if (!take(c)) invalid(std::string("expected ") + c);
    }
    void space() {
        while (take(' ') || take('\t') || take('\r') || take('\n')) {}
    }
    unsigned hex4() {
        unsigned n = 0;
        for (int i = 0; i < 4; ++i) {
            const auto c = static_cast<unsigned>(get());
            n *= 16;
            if (c >= '0' && c <= '9') n += c - '0';
            else if (c >= 'A' && c <= 'F') n += c - 'A' + 10;
            else if (c >= 'a' && c <= 'f') n += c - 'a' + 10;
            else invalid("bad Unicode escape");
        }
        return n;
    }
    void escape(std::string& out) {
        const int ch = get();
        switch (ch) {
        case '"': case '\\': case '/': out += static_cast<char>(ch); break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
            auto code = hex4();
            if (code >= 0xd800 && code <= 0xdbff) {
                expect('\\');
                expect('u');
                const auto low = hex4();
                if (low < 0xdc00 || low > 0xdfff) invalid("missing low surrogate");
                code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
            } else if (code >= 0xdc00 && code <= 0xdfff) {
                invalid("unpaired surrogate");
            }
            utf8(out, code);
            break;
        }
        default: invalid("bad escape");
        }
    }
    std::string string() {
        expect('"');
        std::string out;
        for (;;) {
            const int c = get();
            if (c == '"') return out;
            if (c < 32) invalid("unescaped control character");
            if (c == '\\') {
                escape(out);
            } else if (c < 128) {
                out += static_cast<char>(c);
            } else {
                if (c < 0xc2 || c > 0xf4) invalid("bad UTF-8");
                const int n = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
                unsigned code = c & (0x3f >> n);
                for (int i = 0; i < n; ++i) {
                    const int next = get();
                    if ((next & 0xc0) != 0x80) invalid("bad UTF-8 continuation");
                    code = (code << 6) | (next & 0x3f);
                }
                if ((n == 2 && code < 0x800) || (n == 3 && code < 0x10000) ||
                    (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff) invalid("bad UTF-8 scalar");
                utf8(out, code);
            }
        }
    }
    Json number() {
        std::string text;
        auto digits = [&] {
            const auto start = text.size();
            while (peek() >= '0' && peek() <= '9') text += static_cast<char>(get());
            if (start == text.size()) invalid("expected digits");
        };
        if (take('-')) text += '-';
        if (take('0')) text += '0';
        else digits();
        if (take('.')) {
            text += '.';
            digits();
        }
        if (peek() == 'E' || peek() == 'e') {
            text += static_cast<char>(get());
            if (peek() == '+' || peek() == '-') text += static_cast<char>(get());
            digits();
        }
        return Json::Number{std::move(text)};
    }
    Json value(unsigned depth) {
        if (depth > 64) invalid("excessive nesting");
        space();
        if (take('{')) {
            Json::Object obj;
            space();
            if (!take('}')) {
                do {
                    space();
                    auto key = string();
                    space();
                    expect(':');
                    if (!obj.emplace(std::move(key), value(depth + 1)).second) invalid("duplicate key");
                    space();
                } while (take(','));
                expect('}');
            }
            return obj;
        }
        if (take('[')) {
            Json::Array arr;
            space();
            if (!take(']')) {
                do {
                    arr.push_back(value(depth + 1));
                    space();
                } while (take(','));
                expect(']');
            }
            return arr;
        }
        if (peek() == '"') return string();
        if (take('t')) { expect('r'); expect('u'); expect('e'); return true; }
        if (take('f')) { expect('a'); expect('l'); expect('s'); expect('e'); return false; }
        if (take('n')) { expect('u'); expect('l'); expect('l'); return nullptr; }
        return number();
    }
};

void quote(std::string& out, const std::string& s) {
    constexpr char digits[] = "0123456789abcdef";
    out += '"';
    for (char byte : s) {
        const auto c = static_cast<unsigned char>(byte);
        if (c < 32) {
            out += "\\u00";
            out += digits[c >> 4];
            out += digits[c & 15];
        } else {
            if (c == '"' || c == '\\') out += '\\';
            out += static_cast<char>(c);
        }
    }
    out += '"';
}

} // namespace

Json Json::parse(std::istream& input, std::uint64_t length) {
    return Reader(input, length).parse();
}

const Json::Object& Json::object() const {
    if (auto* v = std::get_if<Object>(&value_)) return *v;
    invalid("expected object");
}
Json::Object& Json::object() {
    if (auto* v = std::get_if<Object>(&value_)) return *v;
    invalid("expected object");
}
const Json::Array& Json::array() const {
    if (auto* v = std::get_if<Array>(&value_)) return *v;
    invalid("expected array");
}
const std::string& Json::str() const {
    if (auto* v = std::get_if<std::string>(&value_)) return *v;
    invalid("expected string");
}
bool Json::boolean() const {
    if (auto* v = std::get_if<bool>(&value_)) return *v;
    invalid("expected boolean");
}
std::uint64_t Json::u64() const {
    if (auto* n = std::get_if<Number>(&value_)) {
        std::uint64_t result;
        const auto* end = n->text.data() + n->text.size();
        auto [ptr, ec] = std::from_chars(n->text.data(), end, result);
        if (ec == std::errc{} && ptr == end) return result;
    }
    invalid("expected unsigned 64-bit integer");
}
const Json& Json::at(std::string_view key) const {
    const auto& obj = object();
    if (auto it = obj.find(key); it != obj.end()) return it->second;
    invalid("missing field " + std::string(key));
}
void Json::append(std::string& out) const {
    if (auto* obj = std::get_if<Object>(&value_)) {
        out += '{';
        for (auto& [key, val] : *obj) {
            if (out.back() != '{') out += ',';
            quote(out, key);
            out += ':';
            val.append(out);
        }
        out += '}';
    } else if (auto* arr = std::get_if<Array>(&value_)) {
        out += '[';
        for (auto& val : *arr) {
            if (out.back() != '[') out += ',';
            val.append(out);
        }
        out += ']';
    } else if (auto* s = std::get_if<std::string>(&value_)) quote(out, *s);
    else if (auto* n = std::get_if<Number>(&value_)) out += n->text;
    else if (auto* b = std::get_if<bool>(&value_)) out += *b ? "true" : "false";
    else out += "null";
}
std::string Json::dump() const {
    std::string out;
    append(out);
    return out;
}

} // namespace base_extractor::detail
