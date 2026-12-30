#pragma once

#include "think_loop/token.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace think_loop {

enum class LoopAction { None, SoftPenalty, ForceExitThinking, StopWithReason };
enum class LoopReason { None, PeriodicSuffix, NearDuplicate };
enum class ContentKind { Auto, Prose, Structured };

struct LoopEvent {
    LoopReason reason = LoopReason::None;
    LoopAction action = LoopAction::None;
    std::uint16_t period = 0; // Nonzero only for a periodic token suffix.

    [[nodiscard]] explicit operator bool() const noexcept { return reason != LoopReason::None; }
};

struct LoopGuardConfig {
    std::uint16_t max_period = 256;
    std::uint16_t repetitions = 2;
    std::uint16_t sentence_repetitions = 3; // Zero disables sentence matching.
    LoopAction action = LoopAction::ForceExitThinking;
};

class LoopGuard {
public:
    static constexpr std::size_t period_limit = 256;
    static constexpr std::size_t word_limit = 64;

    explicit LoopGuard(LoopGuardConfig config = {});
    void reset() noexcept;

    // Each call tests the current suffix. Structured spans break both histories.
    [[nodiscard]] LoopEvent observe_token(TokenId token, std::string_view piece = {},
                                          ContentKind kind = ContentKind::Auto) noexcept;
    [[nodiscard]] LoopEvent finish_text() noexcept;

private:
    struct Slot {
        std::uint64_t prefix{};
        TokenId token{};
    };
    struct Verification {
        std::uint64_t through{};
        bool mismatch{};
    };
    struct Sentence {
        std::array<std::uint64_t, word_limit> words{};
        std::size_t size{};
    };
    struct Layout {
        enum class Prefix { Start, Number, Marker, Ticks, Text, Structured };
        Prefix prefix = Prefix::Start;
        unsigned ticks{};
        bool fenced{};
        [[nodiscard]] bool structured(std::string_view piece) noexcept;
    };

    [[nodiscard]] const Slot& at(std::uint64_t pos) const noexcept {
        return history_[static_cast<std::size_t>(pos) & mask_];
    }
    [[nodiscard]] std::uint16_t push(TokenId token) noexcept;
    [[nodiscard]] bool matches(std::size_t period, std::size_t length) noexcept;
    [[nodiscard]] bool read_piece(std::string_view piece) noexcept;
    void end_word() noexcept;
    [[nodiscard]] bool end_sentence() noexcept;
    [[nodiscard]] bool similar() const noexcept;
    void break_history() noexcept;

    static constexpr std::size_t bucket_count = 1024;
    LoopGuardConfig config_;
    std::vector<Slot> history_;
    std::size_t mask_{};
    std::array<std::uint64_t, period_limit + 1> powers_{};
    std::array<std::uint64_t, bucket_count> heads_{};
    std::array<std::uint64_t, period_limit> previous_{};
    std::uint64_t position_{};
    std::uint64_t available_{};
    std::uint64_t run_{};
    std::array<Verification, period_limit + 1> verified_{};

    Layout layout_;
    Sentence current_;
    Sentence reference_;
    std::uint64_t word_{};
    bool in_word_{};
    std::uint16_t sentences_{};
};

} // namespace think_loop
