#include "tdml/merkle.hpp"

#include <chrono>
#include <string_view>

namespace tdml {
namespace {

bool valid_text(std::string_view text) noexcept {
    if (text.empty()) return false;
    std::size_t i = 0;
    while (i < text.size()) {
        const auto first = static_cast<unsigned char>(text[i++]);
        if (first < 0x20 || first == 0x7f) return false;
        if (first < 0x80) continue;
        if (first < 0xc2 || first > 0xf4) return false;

        const unsigned extra = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        if (extra > text.size() - i) return false;
        const auto second = static_cast<unsigned char>(text[i]);
        // Reject C1 controls, overlong encodings, surrogates and values above U+10FFFF.
        if ((first == 0xc2 && second < 0xa0) ||
            (first == 0xe0 && second < 0xa0) ||
            (first == 0xed && second > 0x9f) ||
            (first == 0xf0 && second < 0x90) ||
            (first == 0xf4 && second > 0x8f)) return false;
        for (unsigned j = 0; j < extra; ++j) {
            if ((static_cast<unsigned char>(text[i++]) & 0xc0) != 0x80) return false;
        }
    }
    return true;
}

bool valid_path(std::string_view path) noexcept {
    if (!valid_text(path) || path.find_first_of(":\\") != path.npos) return false;
    for (;;) {
        const auto end = path.find('/');
        const auto part = path.substr(0, end);
        if (part.empty() || part == "." || part == "..") return false;
        if (end == path.npos) return true;
        path.remove_prefix(end + 1);
    }
}

bool valid_time(std::string_view text) noexcept {
    constexpr std::string_view pattern = "####-##-##T##:##:##Z";
    if (text.size() != pattern.size()) return false;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == '#') {
            if (text[i] < '0' || text[i] > '9') return false;
        } else if (pattern[i] != text[i]) {
            return false;
        }
    }
    const auto pair = [text](std::size_t i) {
        return static_cast<unsigned>(10 * (text[i] - '0') + (text[i + 1] - '0'));
    };
    const int year = static_cast<int>(pair(0) * 100 + pair(2));
    const std::chrono::year_month_day date{
        std::chrono::year{year}, std::chrono::month{pair(5)}, std::chrono::day{pair(8)}};
    return year > 0 && date.ok() && pair(11) < 24 && pair(14) < 60 && pair(17) < 60;
}

} // namespace

bool valid_shard(const Shard& shard) noexcept {
    return valid_text(shard.shard_id) && valid_path(shard.path_rel)
        && valid_text(shard.quality_tier) && valid_text(shard.source_tag)
        && valid_time(shard.created_utc);
}

} // namespace tdml
