// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <charconv>

namespace toolcall::detail {
namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
    while (!s.empty() && space(s.back())) s.remove_suffix(1);
    return s;
}

bool decode_entity(std::string_view s, std::string& result) {
    if (s == "amp") result += '&';
    else if (s == "lt") result += '<';
    else if (s == "gt") result += '>';
    else if (s == "quot") result += '"';
    else if (s == "apos") result += '\'';
    else if (s.starts_with('#')) {
        s.remove_prefix(1);
        const bool hex = s.starts_with('x');
        if (hex) s.remove_prefix(1);
        unsigned value = 0;
        const auto end = s.data() + s.size();
        const auto parsed = std::from_chars(s.data(), end, value, hex ? 16 : 10);
        if (parsed.ec != std::errc{} || parsed.ptr != end || value > 0x10ffff ||
            (value >= 0xd800 && value <= 0xdfff) || !value) return false;
        append_utf8(result, value);
    } else return false;
    return true;
}

// Only the shorthand "=key" and one name attribute are supported.
bool attribute(std::string_view s, std::string& value) {
    if (s.starts_with("name")) s = trim(s.substr(4));
    if (!s.starts_with('=')) return false;
    s = trim(s.substr(1));
    if (s.empty()) return false;
    if (s.front() == '"' || s.front() == '\'') {
        if (s.size() < 2 || s.back() != s.front()) return false;
        const auto quote = s.front();
        s = s.substr(1, s.size() - 2);
        if (s.find(quote) != s.npos) return false;
    } else if (s.find_first_of(" \t\r\n=\"'/") != s.npos) return false;

    while (!s.empty()) {
        if (s.front() == '&') {
            const auto end = s.find(';');
            if (end == s.npos || !decode_entity(s.substr(1, end - 1), value)) return false;
            s.remove_prefix(end + 1);
        } else {
            value += s.front();
            s.remove_prefix(1);
        }
    }
    return !value.empty();
}

void json_text(std::string& out, char c) {
    const auto byte = static_cast<unsigned char>(c);
    if (byte < 0x20) {
        constexpr std::string_view hex = "0123456789abcdef";
        out += "\\u00";
        out += hex[byte >> 4];
        out += hex[byte & 15];
    } else {
        if (c == '\\' || c == '"') out += '\\';
        out += c;
    }
}

} // namespace

bool XmlCall::set_name(std::string_view text) {
    text = trim(text);
    if (text.empty()) return false;
    name = std::string(text);
    name_ready = true;
    place_ = Place::parameters;
    args += '{';
    return true;
}

bool XmlCall::tag(std::string_view token) {
    token = trim(token);
    if (token.empty()) return false;
    if (token.front() == '/') {
        const auto end = trim(token.substr(1));
        if (end.empty()) return false;
        if (place_ == Place::name && end == "name") return set_name(name);
        if (place_ == Place::value && end == parameter_) {
            args += '"';
            place_ = Place::parameters;
            return true;
        }
        if (place_ != Place::parameters) return false;
        if (end == container_) {
            container_.clear();
            return true;
        }
        if (container_.empty() && end == wrapper_) {
            place_ = Place::closed;
            return true;
        }
        return false;
    }

    const auto key = token.substr(0, token.find_first_of("= \r\n\t"));
    if (key.empty() || key.find_first_of("/&\"'") != key.npos) return false;
    const auto attr = trim(token.substr(key.size()));
    if (place_ == Place::before_name) {
        if (key == "name" && attr.empty()) {
            place_ = Place::name;
            return true;
        }
        if (!wrapper_.empty() || (key != "function" && key != "tool")) return false;
        wrapper_ = key;
        if (attr.empty()) return true;
        std::string value;
        return attribute(attr, value) && set_name(value);
    }

    if (place_ != Place::parameters || (had_container_ && container_.empty())) return false;
    if (!had_container_ && (key == "parameters" || key == "arguments") && attr.empty()) {
        if (args.size() != 1) return false;
        had_container_ = true;
        container_ = key;
        return true;
    }

    std::string field;
    if ((key == "parameter" || key == "param") && !attr.empty()) {
        if (!attribute(attr, field)) return false;
    } else if (!container_.empty() && attr.empty()) {
        field = key;
    } else return false;

    parameter_ = key;
    place_ = Place::value;
    if (args.size() > 1) args += ',';
    args += '"';
    for (char c : field) json_text(args, c);
    args += "\":\"";
    return true;
}

bool XmlCall::text(char c) {
    if (place_ != Place::name && place_ != Place::value) return space(c);
    if (in_entity_) {
        if (c != ';') {
            if (entity_.size() >= 16) return false;
            entity_ += c;
            return true;
        }
        in_entity_ = false;
        std::string decoded;
        if (!decode_entity(entity_, decoded)) return false;
        for (char byte : decoded) {
            if (place_ == Place::name) name += byte;
            else json_text(args, byte);
        }
    } else if (c == '&') {
        entity_.clear();
        in_entity_ = true;
    } else if (place_ == Place::name) {
        name += c;
    } else {
        json_text(args, c);
    }
    return true;
}

bool XmlCall::accept(char c) {
    if (!utf8_.accept(c) || (static_cast<unsigned char>(c) < 0x20 && !space(c))) return false;
    if (c == '<') {
        if (in_tag_ || in_entity_) return false;
        tag_.clear();
        in_tag_ = true;
        return true;
    }
    if (!in_tag_) return text(c);
    if (c != '>') {
        tag_ += c;
        return true;
    }
    in_tag_ = false;
    return tag(tag_);
}

bool XmlCall::finish() {
    if (in_tag_ || in_entity_ || utf8_.remaining || !container_.empty()) return false;
    if (place_ != Place::closed && !(place_ == Place::parameters && wrapper_.empty()))
        return false;
    args += '}';
    return true;
}

} // namespace toolcall::detail
