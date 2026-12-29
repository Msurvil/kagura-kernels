#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace train_trace {

enum class Role { system, user, tool_call, tool_result, assistant };

// A flattened event. id is the call ID on a call and its reference on a result.
struct Step {
    Role role{};
    std::uint64_t turn_index{};
    std::int64_t timestamp{};
    std::string_view text{};
    std::string_view id{};
    std::string_view tool{};
    std::string_view arguments{};

    static constexpr Step call(std::uint64_t index, std::int64_t time,
                               std::string_view id, std::string_view tool,
                               std::string_view args) noexcept {
        return {Role::tool_call, index, time, {}, id, tool, args};
    }

    static constexpr Step result(std::uint64_t index, std::int64_t time,
                                 std::string_view id, std::string_view body = {}) noexcept {
        return {Role::tool_result, index, time, body, id};
    }
};

enum class Type { string, integer, boolean, array, object };

struct Field {
    std::string_view key;
    Type type;
    bool required = true;
};

struct ToolSchema {
    std::string_view name;
    std::span<const Field> fields;
    bool allow_extra = true;
};

enum class Mode { reject, trim_incomplete_turn };

struct Options {
    std::span<const ToolSchema> schemas{};
    bool reject_unknown_tools = false;
    Mode mode = Mode::reject;
};

enum class Code {
    ORPHAN_CALL,
    STRAY_RESULT,
    INVALID_JSON_ARGS,
    SCHEMA_MISMATCH,
    NON_MONOTONIC_TS,
    NON_MONOTONIC_TURN,
    EMPTY_TERMINAL,
    DUPLICATE_CALL,
    INVALID_STEP,
    INVALID_SEQUENCE,
    JSON_DEPTH_LIMIT,
    count
};

inline constexpr auto code_count = static_cast<std::size_t>(Code::count);
inline constexpr std::size_t no_position = std::string_view::npos;
inline constexpr std::size_t max_json_depth = 64;

[[nodiscard]] std::string_view code_name(Code code) noexcept;

struct Diagnostic {
    Code code{};
    std::size_t step{}; // Zero-based. steps.size() means end of input.
    std::size_t byte = no_position; // Offset into arguments, when applicable.
};

struct Counts {
    std::array<std::size_t, code_count> values{};

    [[nodiscard]] constexpr std::size_t operator[](Code code) const noexcept {
        const auto i = static_cast<std::size_t>(code);
        return i < code_count ? values[i] : 0;
    }
};

enum class Verdict { accepted, repaired, rejected };

struct Report {
    Verdict verdict = Verdict::rejected;
    std::size_t input_steps{};
    std::size_t kept_steps{};
    Counts issues{};
    std::size_t issue_count{};
    std::size_t written{}; // Number of entries filled in the diagnostic buffer.
};

// On repair, steps.first(report.kept_steps) is a valid, complete trajectory.
// Neither the input nor any schema is modified or retained.
[[nodiscard]] Report verify(std::span<const Step> steps, const Options& options = {},
                            std::span<Diagnostic> diagnostics = {}) noexcept;

struct DatasetHealth {
    std::size_t trajectories{};
    std::size_t accepted{};
    std::size_t repaired{};
    std::size_t rejected{};
    std::size_t input_steps{};
    std::size_t kept_steps{};
    Counts issues{};
    Counts affected{}; // Trajectories with at least one occurrence of each code.

    void add(const Report& report) noexcept;
};

} // namespace train_trace
