// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <utility>

namespace toolcall::detail {

void append_utf8(std::string& out, unsigned value) {
    if (value <= 0x7f) {
        out += static_cast<char>(value);
        return;
    }
    if (value <= 0x7ff) {
        out += static_cast<char>(0xc0 | (value >> 6));
    } else {
        if (value <= 0xffff) {
            out += static_cast<char>(0xe0 | (value >> 12));
        } else {
            out += static_cast<char>(0xf0 | (value >> 18));
            out += static_cast<char>(0x80 | ((value >> 12) & 63));
        }
        out += static_cast<char>(0x80 | ((value >> 6) & 63));
    }
    out += static_cast<char>(0x80 | (value & 63));
}

void JsonCall::start_string(bool key) {
    token_ = Token::string;
    key_ = key;
    capture_ = stack_.size() == 1 && (key || field_ == Field::name);
    decoded_.clear();
}

bool JsonCall::string_byte(char c, std::size_t offset) {
    switch (token_) {
    case Token::string:
        if (static_cast<unsigned char>(c) < 0x20 || !utf8_.accept(c)) return false;
        if (c == '\\') {
            token_ = Token::escape;
        } else if (c == '"') {
            token_ = Token::none;
            if (key_) {
                stack_.back() = Phase::colon;
                if (stack_.size() == 1) {
                    if (decoded_ == "name") {
                        if (name_ready) return false;
                        field_ = Field::name;
                    } else if (decoded_ == "arguments") {
                        if (args_begin != std::string::npos) return false;
                        field_ = Field::args;
                    } else {
                        field_ = Field::other;
                    }
                }
            } else {
                if (capture_) {
                    if (decoded_.empty()) return false;
                    name = std::move(decoded_);
                    name_ready = true;
                }
                end_value(offset + 1);
            }
        } else if (capture_) {
            decoded_ += c;
        }
        return true;

    case Token::escape:
        token_ = Token::string;
        switch (c) {
        case '"': case '\\': case '/': break;
        case 'b': c = '\b'; break;
        case 'f': c = '\f'; break;
        case 'n': c = '\n'; break;
        case 'r': c = '\r'; break;
        case 't': c = '\t'; break;
        case 'u':
            token_ = Token::hex;
            hex_left_ = 4;
            unit_ = 0;
            return true;
        default: return false;
        }
        if (capture_) decoded_ += c;
        return true;

    case Token::pair_slash:
        token_ = Token::pair_u;
        return c == '\\';
    case Token::pair_u:
        token_ = Token::hex;
        hex_left_ = 4;
        unit_ = 0;
        return c == 'u';
    case Token::hex: {
        unsigned digit;
        if (c >= '0' && c <= '9') digit = static_cast<unsigned>(c - '0');
        else if (c >= 'a' && c <= 'f') digit = static_cast<unsigned>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') digit = static_cast<unsigned>(c - 'A' + 10);
        else return false;
        unit_ = (unit_ << 4) | digit;
        if (--hex_left_) return true;
        if (surrogate_) {
            if (unit_ < 0xdc00 || unit_ > 0xdfff) return false;
            unit_ = 0x10000 + ((surrogate_ - 0xd800) << 10) + (unit_ - 0xdc00);
            surrogate_ = 0;
        } else if (unit_ >= 0xd800 && unit_ <= 0xdbff) {
            surrogate_ = unit_;
            token_ = Token::pair_slash;
            return true;
        } else if (unit_ >= 0xdc00 && unit_ <= 0xdfff) {
            return false;
        }
        if (capture_) append_utf8(decoded_, unit_);
        token_ = Token::string;
        return true;
    }
    default: return false;
    }
}

bool JsonCall::number_byte(char c) {
    const bool digit = c >= '0' && c <= '9';
    switch (number_) {
    case Number::minus:
        if (!digit) return false;
        number_ = c == '0' ? Number::zero : Number::integer;
        return true;
    case Number::integer:
        if (digit) return true;
        [[fallthrough]];
    case Number::zero:
        if (c == '.') {
            number_ = Number::dot;
            return true;
        }
        break;
    case Number::dot:
        if (!digit) return false;
        number_ = Number::fraction;
        return true;
    case Number::fraction:
        if (digit) return true;
        break;
    case Number::exp:
        if (c == '+' || c == '-') {
            number_ = Number::sign;
            return true;
        }
        [[fallthrough]];
    case Number::sign:
    case Number::exponent:
        if (!digit) return false;
        number_ = Number::exponent;
        return true;
    }

    if (c != 'E' && c != 'e') return false;
    number_ = Number::exp;
    return true;
}

bool JsonCall::start_value(char c, std::size_t offset) {
    if (stack_.size() == 1) {
        if (field_ == Field::name && c != '"') return false;
        if (field_ == Field::args) args_begin = offset;
    }

    switch (c) {
    case '{': stack_.push_back(Phase::first_key); return true;
    case '[': stack_.push_back(Phase::first_item); return true;
    case '"': start_string(false); return true;
    case 't': literal_ = "rue"; break;
    case 'f': literal_ = "alse"; break;
    case 'n': literal_ = "ull"; break;
    default:
        if (c == '-') number_ = Number::minus;
        else if (c == '0') number_ = Number::zero;
        else if (c >= '1' && c <= '9') number_ = Number::integer;
        else return false;
        token_ = Token::number;
        return true;
    }
    token_ = Token::literal;
    return true;
}

void JsonCall::end_value(std::size_t end) {
    if (stack_.size() == 1 && field_ == Field::args) args_end = end;
}

bool JsonCall::accept(char c, std::size_t offset) {
    if (token_ == Token::literal) {
        if (c != literal_.front()) return false;
        literal_.remove_prefix(1);
        if (literal_.empty()) {
            end_value(offset + 1);
            token_ = Token::none;
        }
        return true;
    }
    if (token_ == Token::number) {
        if (number_byte(c)) return true;
        if (number_ != Number::zero && number_ != Number::integer &&
            number_ != Number::fraction && number_ != Number::exponent) return false;
        // A delimiter ends the number and belongs to the enclosing container.
        end_value(offset);
        token_ = Token::none;
    } else if (token_ != Token::none) {
        return string_byte(c, offset);
    }

    if (space(c)) return true;
    if (stack_.empty()) {
        if (c != '{' || done_) return false;
        stack_.push_back(Phase::first_key);
        return true;
    }

    switch (stack_.back()) {
    case Phase::first_key:
        if (c == '}') break;
        [[fallthrough]];
    case Phase::key:
        if (c != '"') return false;
        start_string(true);
        return true;
    case Phase::colon:
        if (c != ':') return false;
        stack_.back() = Phase::value;
        return true;
    case Phase::value:
        stack_.back() = Phase::object_next;
        return start_value(c, offset);
    case Phase::object_next:
        if (c == '}') break;
        if (c != ',') return false;
        stack_.back() = Phase::key;
        return true;
    case Phase::first_item:
        if (c == ']') break;
        [[fallthrough]];
    case Phase::item:
        stack_.back() = Phase::array_next;
        return start_value(c, offset);
    case Phase::array_next:
        if (c == ']') break;
        if (c != ',') return false;
        stack_.back() = Phase::item;
        return true;
    }

    stack_.pop_back();
    if (stack_.empty()) {
        if (!name_ready || args_end == std::string::npos) return false;
        done_ = true;
    } else {
        end_value(offset + 1);
    }
    return true;
}

} // namespace toolcall::detail
