#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <variant>

namespace toolcall {

using CallId = std::uint64_t;

struct TextDelta {
    std::string_view text;
};

struct ReasoningDelta {
    std::string_view text;
};

struct ToolCallStart {
    CallId id;
    std::string_view name;
};

struct ToolArgDelta {
    CallId id;
    std::string_view json_fragment;
};

struct ToolCallEnd {
    CallId id;
    bool complete = true;
};

enum class WarningCode {
    invalid_syntax,
    missing_name,
    duplicate_field,
    name_too_long,
    nesting_limit,
    unexpected_eof
};

struct ParseRecoveryWarning {
    WarningCode code;
    std::size_t offset; // Zero-based byte offset in this turn, or its length at EOF.
};

// Views are valid only during the synchronous callback.
using Event = std::variant<TextDelta, ReasoningDelta, ToolCallStart,
                           ToolArgDelta, ToolCallEnd, ParseRecoveryWarning>;

} // namespace toolcall
