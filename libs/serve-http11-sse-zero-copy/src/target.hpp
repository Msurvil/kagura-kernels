#pragma once

#include "serve/http.hpp"
#include "syntax.hpp"

#include <charconv>
#include <system_error>

namespace serve::detail {

inline bool decimal(std::string_view s, std::size_t& n) noexcept {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

inline bool unreserved_or_delim(char c) noexcept {
    return alpha(c) || digit(c) || std::string_view("-._~!$&'()*+,;=").find(c) != std::string_view::npos;
}

inline bool uri_component(std::string_view s, std::string_view extra) noexcept {
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%') {
            if (s.size() - i < 3 || !hex(s[i + 1]) || !hex(s[i + 2])) return false;
            i += 2;
        } else if (!unreserved_or_delim(s[i]) && extra.find(s[i]) == std::string_view::npos) {
            return false;
        }
    }
    return true;
}

inline bool ipv4_tail(std::string_view s) noexcept {
    for (int count = 0; count < 4; ++count) {
        const auto dot = s.find('.');
        if ((dot == s.npos) != (count == 3)) return false;
        const auto octet = s.substr(0, dot);
        std::size_t n;
        if ((octet.size() > 1 && octet.front() == '0') || !decimal(octet, n) || n > 255) return false;
        if (dot != s.npos) s.remove_prefix(dot + 1);
    }
    return true;
}

inline bool ipv6_groups(std::string_view s, bool last, unsigned& count) noexcept {
    if (s.empty()) return true;
    for (;;) {
        const auto colon = s.find(':');
        const auto group = s.substr(0, colon);
        if (last && colon == s.npos && group.find('.') != s.npos) {
            count += 2;
            return ipv4_tail(group);
        }
        if (group.empty() || group.size() > 4) return false;
        for (char c : group)
            if (!hex(c)) return false;
        if (++count > 8) return false;
        if (colon == s.npos) return true;
        s.remove_prefix(colon + 1);
    }
}

inline bool ip_literal(std::string_view s) noexcept {
    if (s.empty()) return false;
    if (lower(s.front()) == 'v') {
        s.remove_prefix(1);
        const auto dot = s.find('.');
        if (dot == s.npos || !dot || dot + 1 == s.size()) return false;
        for (char c : s.substr(0, dot))
            if (!hex(c)) return false;
        for (char c : s.substr(dot + 1))
            if (c != ':' && !unreserved_or_delim(c)) return false;
        return true;
    }
    unsigned count = 0;
    const auto gap = s.find("::");
    if (gap == s.npos) return ipv6_groups(s, true, count) && count == 8;
    return ipv6_groups(s.substr(0, gap), false, count)
        && ipv6_groups(s.substr(gap + 2), true, count) && count < 8;
}

inline bool authority(std::string_view s, bool require_port) noexcept {
    if (s.empty()) return false;
    if (s.front() == '[') {
        const auto end = s.find(']');
        if (end == s.npos || !ip_literal(s.substr(1, end - 1))) return false;
        s.remove_prefix(end + 1);
    } else {
        const auto host = s.substr(0, s.find(':'));
        if (host.empty() || host.find(',') != s.npos || !uri_component(host, {})) return false;
        s.remove_prefix(host.size());
    }
    if (s.empty()) return !require_port;
    std::size_t port;
    return s.front() == ':' && decimal(s.substr(1), port) && port <= 65535;
}

inline bool parse_target(request_view& req) noexcept {
    auto s = req.target;
    if (s.empty()) return false;
    if (req.method == "CONNECT") {
        req.authority = s;
        return authority(s, true);
    }
    if (s == "*") {
        req.path = s;
        return req.method == "OPTIONS";
    }
    if (s.front() != '/') {
        if (iequal(s.substr(0, 7), "http://")) s.remove_prefix(7);
        else if (iequal(s.substr(0, 8), "https://")) s.remove_prefix(8);
        else return false;
        req.authority = s.substr(0, s.find_first_of("/?"));
        if (!authority(req.authority, false)) return false;
        s.remove_prefix(req.authority.size());
    }
    const auto q = s.find('?');
    req.path = s.substr(0, q);
    if (q != s.npos) req.query = s.substr(q + 1);
    return uri_component(req.path, "/:@") && uri_component(req.query, "/:@?");
}

} // namespace serve::detail
