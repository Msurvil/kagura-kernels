#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace traj_packer {

using Token = std::uint32_t;
inline constexpr std::uint32_t max_context = 32768;
inline constexpr std::uint32_t full_score = 10000;

[[nodiscard]] constexpr bool supported_context(std::uint32_t length) noexcept {
    return length == 4096 || length == 8192 || length == 16384 || length == max_context;
}

enum class Role : std::uint8_t { system, user, assistant, tool };
enum class Outcome : std::uint8_t { passed, failed, skipped };

// All ranges are half-open offsets into the same token_ids span.
struct Turn {
    Role role;
    std::uint32_t begin;
    std::uint32_t end;
};

struct CodeBlock {
    std::uint32_t begin;
    std::uint32_t end;
};

struct Trajectory {
    std::uint64_t id;
    std::span<const Turn> turns;
    std::span<const CodeBlock> code_blocks;
    std::span<const Outcome> test_outcomes;
    std::span<const Token> token_ids;
};

struct Policy {
    std::uint32_t context = 4096;
    std::uint32_t min_tokens = 16;
    std::uint32_t min_pass_bp = 8000;
    std::uint32_t max_repeat_bp = 3000;
};

enum class Reason : std::uint32_t {
    none          = 0,
    bad_turns     = 1u << 0,
    missing_code  = 1u << 1,
    bad_code      = 1u << 2,
    no_tests      = 1u << 3,
    bad_outcome   = 1u << 4,
    low_pass_rate = 1u << 5,
    repetition    = 1u << 6,
    too_short     = 1u << 7,
    too_long      = 1u << 8
};

constexpr Reason operator|(Reason left, Reason right) noexcept {
    return static_cast<Reason>(static_cast<std::uint32_t>(left) |
                               static_cast<std::uint32_t>(right));
}

[[nodiscard]] constexpr bool has_reason(Reason mask, Reason flag) noexcept {
    return (static_cast<std::uint32_t>(mask) & static_cast<std::uint32_t>(flag)) != 0;
}

struct ReasonName {
    Reason flag;
    std::string_view name;
};

inline constexpr std::array reason_names{
    ReasonName{Reason::bad_turns, "bad_turns"},
    ReasonName{Reason::missing_code, "missing_code"},
    ReasonName{Reason::bad_code, "bad_code"},
    ReasonName{Reason::no_tests, "no_tests"},
    ReasonName{Reason::bad_outcome, "bad_outcome"},
    ReasonName{Reason::low_pass_rate, "low_pass_rate"},
    ReasonName{Reason::repetition, "repetition"},
    ReasonName{Reason::too_short, "too_short"},
    ReasonName{Reason::too_long, "too_long"}
};

struct Score {
    Reason reasons = Reason::none;
    std::uint32_t structure_bp = 0;
    std::uint32_t verification_bp = 0;
    std::optional<std::uint32_t> repetition_bp;
    std::uint32_t length_bp = 0;

    [[nodiscard]] constexpr bool accepted() const noexcept { return reasons == Reason::none; }

    [[nodiscard]] constexpr std::uint32_t quality_bp() const noexcept {
        const auto novelty = full_score - repetition_bp.value_or(full_score);
        return (structure_bp + verification_bp + novelty + length_bp) / 4;
    }

    bool operator==(const Score&) const = default;
};

class Scorer {
public:
    // Throws std::invalid_argument for inconsistent bounds or thresholds.
    explicit Scorer(Policy policy = {});
    [[nodiscard]] Score evaluate(const Trajectory& trajectory) const noexcept;

private:
    Policy policy_;
};

} // namespace traj_packer
