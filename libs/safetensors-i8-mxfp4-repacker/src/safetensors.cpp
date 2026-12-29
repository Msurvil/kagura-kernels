#include <mxfp4/safetensors.hpp>

#include "checked.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <set>
#include <string_view>
#include <utility>

namespace mxfp4 {
namespace {

std::uint64_t element_bytes(std::string_view dtype) {
    if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E5M2" ||
        dtype == "F8_E4M3" || dtype == "F8_E8M0") return 1;
    if (dtype == "U16" || dtype == "I16" || dtype == "F16" || dtype == "BF16") return 2;
    if (dtype == "U32" || dtype == "I32" || dtype == "F32") return 4;
    if (dtype == "U64" || dtype == "I64" || dtype == "F64" || dtype == "C64") return 8;
    throw std::invalid_argument("unsupported Safetensors dtype");
}

void validate_ranges(const Header& header, std::uint64_t payload) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    ranges.reserve(header.tensors.size());
    for (const auto& item : header.tensors) {
        const auto& t = item.second;
        if (t.begin > t.end || t.end > payload)
            throw std::invalid_argument("tensor outside data section");
        auto size = element_bytes(t.dtype);
        for (auto dimension : t.shape) size = detail::multiply(size, dimension);
        if (size != t.end - t.begin)
            throw std::invalid_argument("tensor size disagrees with dtype and shape");
        ranges.emplace_back(t.begin, t.end);
    }
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t cursor = 0;
    for (auto [first, last] : ranges) {
        if (first != cursor) throw std::invalid_argument("gap or overlap in tensor data");
        cursor = last;
    }
    if (cursor != payload) throw std::invalid_argument("unindexed tensor data");
}

void append_codepoint(std::string& out, unsigned value) {
    if (value < 0x80) {
        out.push_back(static_cast<char>(value));
        return;
    }
    const auto next = [&](unsigned bits) {
        out.push_back(static_cast<char>(0x80u | (bits & 63u)));
    };
    if (value < 0x800) {
        out.push_back(static_cast<char>(0xc0u | (value >> 6)));
    } else {
        if (value < 0x10000) {
            out.push_back(static_cast<char>(0xe0u | (value >> 12)));
        } else {
            out.push_back(static_cast<char>(0xf0u | (value >> 18)));
            next(value >> 12);
        }
        next(value >> 6);
    }
    next(value);
}

// The grammar has fixed depth. Unknown values are rejected without recursion.
class TableParser {
public:
    TableParser(std::string_view text, HeaderLimits limits) : text_(text), limits_(limits) {}

    void parse(Header& header) {
        if (get() != '{') fail("expected opening brace at byte zero");
        bool has_metadata = false;
        if (!take('}')) {
            do {
                auto name = string();
                expect(':');
                if (name == "__metadata__") {
                    if (has_metadata) fail("duplicate metadata");
                    has_metadata = true;
                    metadata();
                } else {
                    if (header.tensors.size() >= limits_.max_tensors) fail("too many tensors");
                    if (!header.tensors.emplace(std::move(name), tensor()).second)
                        fail("duplicate tensor name");
                }
            } while (take(','));
            expect('}');
        }
        while (position_ < text_.size())
            if (get() != ' ') fail("invalid trailing header padding");
    }

private:
    std::string_view text_;
    HeaderLimits limits_;
    std::size_t position_ = 0;

    [[noreturn]] void fail(const char* message) const {
        throw std::invalid_argument(std::string(message) + " at header byte " +
                                    std::to_string(position_));
    }

    unsigned char get() {
        if (position_ == text_.size()) fail("truncated JSON");
        return static_cast<unsigned char>(text_[position_++]);
    }

    void whitespace() {
        while (position_ < text_.size()) {
            const char c = text_[position_];
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') break;
            ++position_;
        }
    }

    bool take(char c) {
        whitespace();
        if (position_ == text_.size() || text_[position_] != c) return false;
        ++position_;
        return true;
    }

    void expect(char c) {
        if (!take(c)) fail("unexpected JSON token");
    }

    unsigned hex4() {
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            const auto c = get();
            value *= 16;
            if (c >= '0' && c <= '9') value += c - '0';
            else if (c >= 'a' && c <= 'f') value += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') value += c - 'A' + 10;
            else fail("invalid Unicode escape");
        }
        return value;
    }

    unsigned unicode_escape() {
        unsigned code = hex4();
        if (code >= 0xd800 && code < 0xdc00) {
            if (get() != '\\' || get() != 'u') fail("missing low surrogate");
            const unsigned low = hex4();
            if (low < 0xdc00 || low > 0xdfff) fail("invalid low surrogate");
            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
        } else if (code >= 0xdc00 && code <= 0xdfff) {
            fail("lone low surrogate");
        }
        return code;
    }

    void utf8(std::string& out, unsigned lead) {
        if (lead < 0xc2 || lead > 0xf4) fail("invalid UTF-8 lead byte");
        const unsigned count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        unsigned code = lead & (0x3fu >> count);
        for (unsigned i = 0; i < count; ++i) {
            const unsigned c = get();
            if ((c & 0xc0) != 0x80) fail("invalid UTF-8 continuation");
            code = (code << 6) | (c & 63);
        }
        if ((count == 2 && code < 0x800) || (count == 3 && code < 0x10000) ||
            (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff)
            fail("invalid UTF-8 code point");
        append_codepoint(out, code);
    }

    std::string string() {
        expect('"');
        std::string out;
        for (;;) {
            const auto c = get();
            if (c == '"') return out;
            if (c < 32) fail("unescaped control character");
            if (c >= 128) {
                utf8(out, c);
            } else if (c != '\\') {
                out.push_back(static_cast<char>(c));
            } else {
                const auto escape = get();
                switch (escape) {
                    case '"': case '\\': case '/': out.push_back(static_cast<char>(escape)); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': append_codepoint(out, unicode_escape()); break;
                    default: fail("invalid string escape");
                }
            }
        }
    }

    std::uint64_t number() {
        whitespace();
        const char* first = text_.data() + position_;
        std::uint64_t value = 0;
        const auto result = std::from_chars(first, text_.data() + text_.size(), value);
        if (result.ec != std::errc{} || (result.ptr - first > 1 && *first == '0'))
            fail("expected unsigned decimal integer");
        position_ = static_cast<std::size_t>(result.ptr - text_.data());
        return value;
    }

    void metadata() {
        expect('{');
        std::set<std::string> keys;
        if (take('}')) return;
        do {
            if (keys.size() >= limits_.max_tensors) fail("too many metadata keys");
            if (!keys.insert(string()).second) fail("duplicate metadata key");
            expect(':');
            string();
        } while (take(','));
        expect('}');
    }

    Tensor tensor() {
        expect('{');
        Tensor result;
        unsigned fields = 0;
        do {
            const auto key = string();
            expect(':');
            if (key == "dtype" && !(fields & 1)) {
                fields |= 1;
                result.dtype = string();
            } else if (key == "shape" && !(fields & 2)) {
                fields |= 2;
                expect('[');
                if (!take(']')) {
                    do {
                        if (result.shape.size() >= limits_.max_rank) fail("rank exceeds limit");
                        result.shape.push_back(number());
                    } while (take(','));
                    expect(']');
                }
            } else if (key == "data_offsets" && !(fields & 4)) {
                fields |= 4;
                expect('[');
                result.begin = number();
                expect(',');
                result.end = number();
                expect(']');
            } else {
                fail("unknown or duplicate tensor field");
            }
        } while (take(','));
        expect('}');
        if (fields != 7) fail("missing tensor field");
        return result;
    }
};

} // namespace

Header parse_header(Reader& source, HeaderLimits limits) {
    const auto length = source.size();
    std::array<std::uint8_t, 8> prefix{};
    if (length < prefix.size()) throw std::invalid_argument("missing Safetensors length");
    source.read(0, prefix);
    std::uint64_t count = 0;
    for (unsigned i = 0; i < 8; ++i) count |= std::uint64_t(prefix[i]) << (8 * i);
    if (count < 2 || count > length - 8 || count > limits.max_header_bytes ||
        count > std::string{}.max_size())
        throw std::invalid_argument("invalid Safetensors header length");

    std::string json(static_cast<std::size_t>(count), '\0');
    source.read(8, {reinterpret_cast<std::uint8_t*>(json.data()), json.size()});
    Header header;
    header.data_start = 8 + count;
    TableParser(json, limits).parse(header);
    validate_ranges(header, length - header.data_start);
    return header;
}

} // namespace mxfp4
