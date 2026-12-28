// SPDX-License-Identifier: MIT
#pragma once

#include <safetensors/safetensors.hpp>

#include <charconv>
#include <system_error>
#include <utility>

namespace safetensors::detail {

// The schema selects each next production. There is no recursive value parser.
class Json {
public:
    Json(std::string_view input, std::vector<std::unique_ptr<std::string>>& storage)
        : input_(input), storage_(storage) {}

    [[nodiscard]] Error error() const { return {code_, 8 + pos_}; }
    bool fail(ErrorCode code) {
        code_ = code;
        return false;
    }

    void whitespace() {
        while (pos_ < input_.size()) {
            const char c = input_[pos_];
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') break;
            ++pos_;
        }
    }

    bool finish() {
        whitespace();
        return pos_ == input_.size() || fail(ErrorCode::invalid_json);
    }

    bool take(char c) {
        if (pos_ == input_.size() || input_[pos_] != c) return false;
        ++pos_;
        return true;
    }

    bool expect(char c) {
        return take(c) || fail(ErrorCode::invalid_json);
    }

    template<class Field>
    bool object(Field field) {
        if (!expect('{')) return false;
        whitespace();
        if (take('}')) return true;
        for (;;) {
            std::string_view key;
            if (!string(key)) return false;
            whitespace();
            if (!expect(':')) return false;
            whitespace();
            if (!field(key)) return false;
            whitespace();
            if (take('}')) return true;
            if (!expect(',')) return false;
            whitespace();
        }
    }

    bool number(std::uint64_t& value) {
        const auto* first = input_.data() + pos_;
        const auto* last = input_.data() + input_.size();
        const auto [end, ec] = std::from_chars(first, last, value, 10);
        if (ec != std::errc{} || (*first == '0' && end - first != 1))
            return fail(ErrorCode::invalid_number);
        pos_ += static_cast<std::size_t>(end - first);
        return true;
    }

    bool string(std::string_view& out) {
        if (!expect('"')) return false;
        auto start = pos_;
        std::unique_ptr<std::string> decoded;
        while (pos_ < input_.size()) {
            const auto c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"') {
                const auto tail = input_.substr(start, pos_ - 1 - start);
                if (!decoded) {
                    out = tail;
                } else {
                    decoded->append(tail);
                    out = *decoded;
                    storage_.push_back(std::move(decoded));
                }
                return true;
            }
            if (c == '\\') {
                if (!decoded) decoded = std::make_unique<std::string>();
                decoded->append(input_.substr(start, pos_ - 1 - start));
                if (!escape(*decoded)) return false;
                start = pos_;
            } else if (c < 0x20) {
                return fail(ErrorCode::invalid_json);
            } else if (c >= 0x80 && !utf8(c)) {
                return false;
            }
        }
        return fail(ErrorCode::invalid_json);
    }

private:
    bool utf8(unsigned char lead) {
        if (lead < 0xc2 || lead > 0xf4) return fail(ErrorCode::invalid_utf8);
        const unsigned count = lead < 0xe0 ? 1u : lead < 0xf0 ? 2u : 3u;
        unsigned cp = lead & (0x3fu >> count);
        for (unsigned i = 0; i < count; ++i) {
            if (pos_ == input_.size()) return fail(ErrorCode::invalid_utf8);
            const auto byte = static_cast<unsigned char>(input_[pos_++]);
            if ((byte & 0xc0u) != 0x80u) return fail(ErrorCode::invalid_utf8);
            cp = (cp << 6u) | (byte & 0x3fu);
        }
        if ((count == 2 && cp < 0x800) || (count == 3 && cp < 0x10000) ||
            (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff)
            return fail(ErrorCode::invalid_utf8);
        return true;
    }

    bool hex4(unsigned& value) {
        value = 0;
        for (int i = 0; i < 4; ++i) {
            if (pos_ == input_.size()) return fail(ErrorCode::invalid_json);
            const char c = input_[pos_++];
            value <<= 4u;
            if (c >= '0' && c <= '9') value |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<unsigned>(c - 'a') + 10u;
            else if (c >= 'A' && c <= 'F') value |= static_cast<unsigned>(c - 'A') + 10u;
            else return fail(ErrorCode::invalid_json);
        }
        return true;
    }

    static void append_codepoint(std::string& out, unsigned cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
            return;
        }
        const auto continuation = [&](unsigned bits) {
            out.push_back(static_cast<char>(0x80u | (bits & 0x3fu)));
        };
        if (cp < 0x800) {
            out.push_back(static_cast<char>(0xc0u | (cp >> 6u)));
        } else {
            if (cp < 0x10000) {
                out.push_back(static_cast<char>(0xe0u | (cp >> 12u)));
            } else {
                out.push_back(static_cast<char>(0xf0u | (cp >> 18u)));
                continuation(cp >> 12u);
            }
            continuation(cp >> 6u);
        }
        continuation(cp);
    }

    bool escape(std::string& out) {
        if (pos_ == input_.size()) return fail(ErrorCode::invalid_json);
        const char c = input_[pos_++];
        switch (c) {
        case '"': case '/': case '\\': out.push_back(c); return true;
        case 'b': out.push_back('\b'); return true;
        case 'f': out.push_back('\f'); return true;
        case 'n': out.push_back('\n'); return true;
        case 'r': out.push_back('\r'); return true;
        case 't': out.push_back('\t'); return true;
        case 'u': break;
        default: return fail(ErrorCode::invalid_json);
        }
        unsigned cp;
        if (!hex4(cp)) return false;
        if (cp >= 0xd800 && cp <= 0xdbff) {
            unsigned low;
            if (!expect('\\') || !expect('u') || !hex4(low)) return false;
            if (low < 0xdc00 || low > 0xdfff) return fail(ErrorCode::invalid_json);
            cp = 0x10000u + ((cp - 0xd800u) << 10u) + low - 0xdc00u;
        } else if (cp >= 0xdc00 && cp <= 0xdfff) {
            return fail(ErrorCode::invalid_json);
        }
        append_codepoint(out, cp);
        return true;
    }

    std::string_view input_;
    std::vector<std::unique_ptr<std::string>>& storage_;
    std::size_t pos_ = 0;
    ErrorCode code_ = ErrorCode::invalid_json;
};

} // namespace safetensors::detail
