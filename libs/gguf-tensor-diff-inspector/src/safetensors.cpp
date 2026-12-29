#include "detail.hpp"

#include <utility>

namespace ggdiff::detail {
namespace {

// Parse only the Safetensors grammar, with a hard end at the payload boundary.
class Json {
    Header& h;
    int current = -1;

    void next() {
        if (!h.remaining()) {
            current = -1;
        } else {
            current = h.file.get();
            if (current < 0) invalid("truncated JSON header");
            ++h.pos;
        }
    }

    void space() {
        while (current == ' ' || current == '\n' || current == '\r' || current == '\t')
            next();
    }

    bool take(char c) {
        space();
        if (current != c) return false;
        next();
        return true;
    }

    void expect(char c) {
        if (!take(c)) invalid("unexpected Safetensors JSON token");
    }

    unsigned hex4() {
        unsigned result = 0;
        for (unsigned i = 0; i < 4; ++i) {
            result <<= 4;
            if (current >= '0' && current <= '9') result += current - '0';
            else if (current >= 'a' && current <= 'f') result += current - 'a' + 10;
            else if (current >= 'A' && current <= 'F') result += current - 'A' + 10;
            else invalid("invalid Unicode escape");
            next();
        }
        return result;
    }

    void unicode(std::string& s) {
        unsigned cp = hex4();
        if (cp >= 0xd800 && cp <= 0xdbff) {
            if (current != '\\') invalid("missing low surrogate");
            next();
            if (current != 'u') invalid("missing low surrogate");
            next();
            const unsigned low = hex4();
            if (low < 0xdc00 || low > 0xdfff) invalid("invalid low surrogate");
            cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
        } else if (cp >= 0xdc00 && cp <= 0xdfff) {
            invalid("unpaired low surrogate");
        }
        if (cp < 128) {
            s += static_cast<char>(cp);
            return;
        }
        const unsigned extra = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
        s += static_cast<char>((0xffu << (7 - extra)) | (cp >> (6 * extra)));
        for (unsigned k = extra; k; --k)
            s += static_cast<char>(0x80 | ((cp >> (6 * (k - 1))) & 63));
    }

    std::string string() {
        expect('"');
        std::string value;
        while (current != '"') {
            if (current < 32) invalid("invalid JSON string");
            if (current != '\\') {
                value += static_cast<char>(current);
                next();
            } else {
                next();
                const int c = current;
                next();
                switch (c) {
                case '"': case '\\': case '/': value += static_cast<char>(c); break;
                case 'b': value += '\b'; break;
                case 'r': value += '\r'; break;
                case 't': value += '\t'; break;
                case 'n': value += '\n'; break;
                case 'f': value += '\f'; break;
                case 'u': unicode(value); break;
                default: invalid("invalid JSON escape");
                }
            }
            if (value.size() > max_name) invalid("JSON string too long");
        }
        next();
        validate_utf8(value);
        return value;
    }

    u64 number() {
        space();
        if (current < '0' || current > '9') invalid("expected unsigned integer");
        if (current == '0') {
            next();
            return 0;
        }
        u64 value = 0;
        while (current >= '0' && current <= '9') {
            const unsigned digit = current - '0';
            if (value > (std::numeric_limits<u64>::max() - digit) / 10)
                invalid("JSON integer overflow");
            value = value * 10 + digit;
            next();
        }
        return value;
    }

    void metadata() {
        expect('{');
        if (take('}')) return;
        do {
            string();
            expect(':');
            string();
        } while (take(','));
        expect('}');
    }

    Tensor tensor(std::string name) {
        Tensor t;
        t.name = std::move(name);
        u64 end = 0;
        unsigned seen = 0;
        expect('{');
        do {
            const auto field = string();
            expect(':');
            if (field == "dtype" && !(seen & 1)) {
                seen |= 1;
                t.dtype = layout(string()).name;
            } else if (field == "shape" && !(seen & 2)) {
                seen |= 2;
                expect('[');
                if (!take(']')) {
                    do {
                        if (t.shape.size() == 64) invalid("excessive tensor rank");
                        t.shape.push_back(number());
                    } while (take(','));
                    expect(']');
                }
            } else if (field == "data_offsets" && !(seen & 4)) {
                seen |= 4;
                expect('[');
                t.offset = number();
                expect(',');
                end = number();
                expect(']');
            } else {
                invalid("unknown or repeated tensor field");
            }
        } while (take(','));
        expect('}');
        if (seen != 7) invalid("incomplete tensor entry");
        measure(t);
        if (end < t.offset || end - t.offset != t.bytes) invalid("invalid tensor byte count");
        return t;
    }

public:
    explicit Json(Header& input) : h(input) { next(); }

    void parse(std::vector<Tensor>& tensors) {
        if (current != '{') invalid("expected Safetensors object");
        next();
        bool has_metadata = false;
        if (!take('}')) {
            do {
                auto name = string();
                expect(':');
                if (name == "__metadata__") {
                    if (has_metadata) invalid("repeated metadata");
                    has_metadata = true;
                    metadata();
                } else {
                    if (tensors.size() == max_tensors) invalid("too many tensors");
                    tensors.push_back(tensor(std::move(name)));
                }
            } while (take(','));
            expect('}');
        }
        space();
        if (current != -1) invalid("trailing JSON tokens");
    }
};

} // namespace

u64 parse_safetensors(Header& h, std::vector<Tensor>& tensors) {
    const u64 length = h.uint64();
    if (length > h.remaining() || length > 100'000'000) invalid("invalid Safetensors length");
    h.limit = h.pos + length;
    Json(h).parse(tensors);
    return h.limit;
}

} // namespace ggdiff::detail
