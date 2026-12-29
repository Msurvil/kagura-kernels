#pragma once

#include <ddr5/pin_budget.hpp>

#include <charconv>
#include <limits>
#include <string_view>

namespace ddr5::detail {

inline MemorySample parse_meminfo(std::string_view text) noexcept {
    Bytes total{}, available{}, free{};
    bool has_total{}, has_available{}, has_free{};

    while (!text.empty()) {
        const auto end = text.find('\n');
        auto line = text.substr(0, end);
        text.remove_prefix(end == text.npos ? text.size() : end + 1);

        const auto read_kib = [&line](std::string_view key, Bytes& value, bool& seen) {
            if (!line.starts_with(key)) {
                return true;
            }
            if (seen) {
                return false;
            }
            seen = true;
            auto field = line.substr(key.size());
            const auto start = field.find_first_not_of(" \t");
            if (start == field.npos) {
                return false;
            }
            field.remove_prefix(start);
            Bytes kib{};
            const auto [ptr, error] =
                std::from_chars(field.data(), field.data() + field.size(), kib);
            if (error != std::errc{} || kib > std::numeric_limits<Bytes>::max() / 1024) {
                return false;
            }
            field.remove_prefix(static_cast<std::size_t>(ptr - field.data()));
            const auto unit = field.find_first_not_of(" \t");
            if (unit == field.npos || unit == 0 || !field.substr(unit).starts_with("kB") ||
                field.find_first_not_of(" \t\r", unit + 2) != field.npos) {
                return false;
            }
            value = kib * 1024;
            return true;
        };
        if (!read_kib("MemTotal:", total, has_total) ||
            !read_kib("MemAvailable:", available, has_available) ||
            !read_kib("MemFree:", free, has_free)) {
            return {};
        }
    }

    // Linux before 3.14 lacks MemAvailable. MemFree is a conservative fallback.
    const MemorySample result{total, has_available ? available : free};
    return (has_available || has_free) && result.valid() ? result : MemorySample{};
}

} // namespace ddr5::detail
