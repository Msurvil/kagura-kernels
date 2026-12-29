#include "trace_dedup/content.hpp"
#include "tokens.hpp"

#include <algorithm>
#include <stdexcept>

namespace trace_dedup {
namespace {

template<class Append>
void emit(std::string_view input, Comments comments, Append append) {
    detail::Tokens tokens(input, comments);
    bool first = true;
    for (auto token = tokens.next(); !token.empty(); token = tokens.next()) {
        if (!first) append(" ");
        append(token);
        first = false;
    }
}

} // namespace

std::string_view normalize_into(std::string_view input, std::span<char> output, Comments comments) {
    std::size_t used = 0;
    emit(input, comments, [&](std::string_view part) {
        if (part.size() > output.size() - used) throw std::length_error("normalization buffer full");
        std::copy(part.begin(), part.end(), output.data() + used);
        used += part.size();
    });
    if (used == 0) return {};
    return {output.data(), used};
}

std::string normalize(std::string_view input, Comments comments) {
    std::string output;
    output.reserve(input.size());
    emit(input, comments, [&](std::string_view part) { output.append(part); });
    return output;
}

std::uint64_t hash64(std::string_view bytes, std::uint64_t seed) noexcept {
    constexpr auto factor = 0xd6e8feb86659fd93ULL;
    auto state = seed ^ ((bytes.size() + 1ULL) * factor);
    while (bytes.size() >= 8) {
        std::uint64_t word = 0;
        for (unsigned i = 0; i < 8; ++i) {
            word |= std::uint64_t{detail::byte(bytes[i])} << (8 * i);
        }
        state = std::rotl(state ^ detail::mix(word + factor), 23) * factor;
        bytes.remove_prefix(8);
    }
    std::uint64_t last = 0;
    for (char c : bytes) last = (last << 8) | detail::byte(c);
    return detail::mix(state ^ last);
}

} // namespace trace_dedup
