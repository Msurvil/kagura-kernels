// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <variant>

namespace toolcall {

using CallId = std::uint64_t;

struct ContentDelta { std::string_view text; };
struct ReasoningDelta { std::string_view text; };
struct ToolCallBegin { CallId id; std::string_view name; };
struct ToolCallArgsDelta { CallId id; std::string_view json_fragment; };
struct ToolCallEnd { CallId id; };

enum class WarningCode { unclosed_think, unclosed_tool, malformed_json, malformed_xml };
struct ParseWarning {
    WarningCode code;
    CallId id; // Zero unless this warning cancels a streamed call.
    std::string_view message;
};

using Event = std::variant<ContentDelta, ReasoningDelta, ToolCallBegin,
                           ToolCallArgsDelta, ToolCallEnd, ParseWarning>;
using Callback = std::function<void(const Event&)>;

struct Markers {
    std::string think_open = "<think>";
    std::string think_close = "</think>";
    std::string tool_open = "<tool_call>";
    std::string tool_close = "</tool_call>";
};

// Streaming begins and argument deltas are provisional until ToolCallEnd.
// Validated delivery withholds all tool events until the closing marker.
enum class Delivery { streaming, validated };

class Parser {
public:
    // Views are valid only during the synchronous callback. Do not reenter the parser.
    explicit Parser(Callback callback, Markers markers = {},
                    Delivery delivery = Delivery::streaming);
    ~Parser();
    Parser(const Parser&) = delete;
    Parser& operator=(const Parser&) = delete;

    void feed(std::string_view chunk);
    void finish(); // Idempotent. Feeding after finish throws std::logic_error.

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace toolcall
