#pragma once

#include "ascii.hpp"
#include "reward_core/code.hpp"

#include <charconv>
#include <cstdint>

namespace reward_core::detail {

inline bool count(std::string_view& text, std::uint32_t& value) noexcept {
    if (text.empty()) return false;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{}) return false;
    text.remove_prefix(static_cast<std::size_t>(result.ptr - text.data()));
    return true;
}

inline bool consistent(TestSummary tests) noexcept {
    return tests.failed <= tests.total && tests.skipped <= tests.total - tests.failed;
}

Report junit_xml(std::string_view xml) noexcept;
} // namespace reward_core::detail
