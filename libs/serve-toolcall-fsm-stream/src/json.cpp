#include <toolcall/parser.hpp>

namespace toolcall {
namespace {

constexpr bool digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

} // namespace

void Parser::begin_json() {
    mode_ = Mode::json;
    token_ = Token::none;
    field_ = Field::other;
    has_arguments_ = copying_ = false;
    depth_ = 1;
    stack_[0] = Phase::first_key;
}

void Parser::close_container() {
    if (--depth_) return;
    if (!active_) return fail(WarningCode::missing_name);
    if (!has_arguments_) argument("{}");
    if (list_) {
        end_call(true);
        mode_ = Mode::separator;
    } else {
        mode_ = Mode::payload_end;
    }
}

// Only envelope keys and the call name need decoding. Skip oversized unknown
// keys, but never truncate a call name.
void Parser::store(char byte) {
    if (length_ < name_.size()) name_[length_++] = byte;
    else if (role_ == StringRole::name) fail(WarningCode::name_too_long);
}

void Parser::decoded(unsigned cp) {
    if (role_ == StringRole::skip) return;
    if (cp <= 0x7f) return store(static_cast<char>(cp));
    const unsigned extra = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
    const unsigned lead = extra == 1 ? 0xc0 : extra == 2 ? 0xe0 : 0xf0;
    store(static_cast<char>(lead | (cp >> (6 * extra))));
    for (unsigned n = extra; n && mode_ == Mode::json; --n)
        store(static_cast<char>(0x80 | ((cp >> (6 * (n - 1))) & 63)));
}

void Parser::finish_string() {
    token_ = Token::none;
    if (role_ == StringRole::name) {
        if (!length_) return fail(WarningCode::missing_name);
        start_call();
    } else if (role_ == StringRole::key) {
        const std::string_view key(name_.data(), length_);
        if (key == "name") field_ = Field::name;
        else if (key == "arguments" || key == "parameters") field_ = Field::arguments;
        else field_ = Field::other;
    }
}

void Parser::string_byte(unsigned char c) {
    switch (escape_) {
    case Escape::plain:
        if (c == '"') return finish_string();
        if (c == '\\') escape_ = Escape::slash;
        else if (c < 0x20) fail();
        else if (role_ != StringRole::skip) store(static_cast<char>(c));
        return;
    case Escape::low_slash:
        if (c != '\\') return fail();
        escape_ = Escape::low_u;
        return;
    case Escape::low_u:
        if (c != 'u') return fail();
        [[fallthrough]];
    case Escape::slash:
        escape_ = Escape::plain;
        switch (c) {
        case 'u':
            escape_ = Escape::hex;
            hex_ = digits_ = 0;
            return;
        case '"': case '/': case '\\': return decoded(c);
        case 'b': return decoded('\b');
        case 'f': return decoded('\f');
        case 'n': return decoded('\n');
        case 'r': return decoded('\r');
        case 't': return decoded('\t');
        default: return fail();
        }
    case Escape::hex:
        hex_ <<= 4;
        if (c >= '0' && c <= '9') hex_ |= static_cast<unsigned>(c - '0');
        else if (c >= 'a' && c <= 'f') hex_ |= static_cast<unsigned>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') hex_ |= static_cast<unsigned>(c - 'A' + 10);
        else return fail();
        if (++digits_ < 4) return;
        if (high_) {
            if (hex_ < 0xdc00 || hex_ > 0xdfff) return fail();
            hex_ = 0x10000 + (high_ - 0xd800) * 1024 + (hex_ - 0xdc00);
            high_ = 0;
        } else if (hex_ >= 0xd800 && hex_ <= 0xdbff) {
            high_ = hex_;
            escape_ = Escape::low_slash;
            return;
        } else if (hex_ >= 0xdc00 && hex_ <= 0xdfff) {
            return fail();
        }
        escape_ = Escape::plain;
        decoded(hex_);
        return;
    }
}

// False leaves the current delimiter for the surrounding container's state.
bool Parser::number_byte(char c) {
    switch (token_) {
    case Token::minus:
        if (!digit(c)) break;
        token_ = c == '0' ? Token::zero : Token::integer;
        return true;
    case Token::integer:
        if (digit(c)) return true;
        [[fallthrough]];
    case Token::zero:
        if (c == '.') {
            token_ = Token::dot;
            return true;
        }
        [[fallthrough]];
    case Token::fraction:
        if (token_ == Token::fraction && digit(c)) return true;
        if (c == 'e' || c == 'E') {
            token_ = Token::exponent;
            return true;
        }
        token_ = Token::none;
        return false;
    case Token::dot:
        if (!digit(c)) break;
        token_ = Token::fraction;
        return true;
    case Token::exponent:
        if (c == '+' || c == '-') {
            token_ = Token::sign;
            return true;
        }
        [[fallthrough]];
    case Token::sign:
        if (!digit(c)) break;
        token_ = Token::power;
        return true;
    case Token::power:
        if (digit(c)) return true;
        token_ = Token::none;
        return false;
    default: return false;
    }
    fail();
    return true;
}

void Parser::json_value(char c) {
    role_ = StringRole::skip;
    if (depth_ == 1) {
        if (field_ == Field::name) {
            if (active_) return fail(WarningCode::duplicate_field);
            if (c != '"') return fail();
            role_ = StringRole::name;
            length_ = 0;
        } else if (field_ == Field::arguments) {
            if (!active_) return fail(WarningCode::missing_name);
            if (has_arguments_) return fail(WarningCode::duplicate_field);
            copying_ = has_arguments_ = true;
        }
    }

    switch (c) {
    case '[': case '{':
        if (depth_ == stack_.size()) return fail(WarningCode::nesting_limit);
        stack_[depth_++] = c == '[' ? Phase::first_element : Phase::first_key;
        return;
    case '"':
        token_ = Token::string;
        escape_ = Escape::plain;
        high_ = 0;
        return;
    case '-': token_ = Token::minus; return;
    case 't': literal_ = "rue"; break;
    case 'f': literal_ = "alse"; break;
    case 'n': literal_ = "ull"; break;
    default:
        if (!digit(c)) return fail();
        token_ = c == '0' ? Token::zero : Token::integer;
        return;
    }
    token_ = Token::literal;
}

void Parser::json_byte(const char* p) {
    const char c = *p;
    const auto append = [this, p] {
        if (!fragment_size_) fragment_ = p;
        ++fragment_size_;
    };
    if (token_ != Token::none && token_ != Token::string && token_ != Token::literal) {
        if (number_byte(c)) {
            if (copying_) append();
            return;
        }
    }
    // The first byte after a complete argument belongs to the envelope.
    if (copying_ && depth_ == 1 && token_ == Token::none) {
        copying_ = false;
        flush_fragment();
    }
    if (copying_) append();
    if (token_ == Token::string) return string_byte(static_cast<unsigned char>(c));
    if (token_ == Token::literal) {
        if (c != literal_.front()) return fail();
        literal_.remove_prefix(1);
        if (literal_.empty()) token_ = Token::none;
        return;
    }
    if (c == ' ' || c == '\r' || c == '\n' || c == '\t') return;

    auto& phase = stack_[depth_ - 1];
    switch (phase) {
    case Phase::first_key:
        if (c == '}') return close_container();
        [[fallthrough]];
    case Phase::key:
        if (c != '"') return fail();
        token_ = Token::string;
        escape_ = Escape::plain;
        high_ = 0;
        length_ = 0;
        role_ = depth_ == 1 ? StringRole::key : StringRole::skip;
        phase = Phase::colon;
        return;
    case Phase::colon:
        if (c != ':') return fail();
        phase = Phase::member;
        return;
    case Phase::first_element:
        if (c == ']') return close_container();
        [[fallthrough]];
    case Phase::element:
    case Phase::member: {
        phase = phase == Phase::member ? Phase::object_end : Phase::array_end;
        const bool was_copying = copying_;
        json_value(c);
        if (!was_copying && copying_) append();
        return;
    }
    case Phase::object_end:
        if (c == '}') return close_container();
        if (c != ',') return fail();
        phase = Phase::key;
        return;
    case Phase::array_end:
        if (c == ']') return close_container();
        if (c != ',') return fail();
        phase = Phase::element;
        return;
    }
}

} // namespace toolcall
