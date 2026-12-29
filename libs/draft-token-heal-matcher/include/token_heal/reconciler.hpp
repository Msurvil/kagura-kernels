#pragma once

#include "token_heal/vocabulary.hpp"

#include <optional>

namespace token_heal {

using Tokens = std::span<const TokenId>;

struct HealingPrefix {
    std::size_t kept_prompt_tokens;
    std::string_view prefix_bytes;
    std::span<const MaskWord> mask;
};

struct DraftBoundary {
    static constexpr std::size_t unmatched = static_cast<std::size_t>(-1);

    std::size_t byte_offset; // Absolute in the original prompt + draft.
    std::size_t token_index; // In the reconciled stream, or unmatched after divergence.
    std::size_t intra_token; // Bytes from the start of that token.
};

struct Reconciliation {
    Tokens reconciled_tokens;                   // Includes the retained prompt.
    std::span<const std::size_t> token_offsets; // Includes the final byte length.
    std::span<const DraftBoundary> draft_boundaries; // Seam, then one per draft step.
    std::size_t kept_prompt_tokens;
    std::size_t rollback_token; // First differing token in prompt + draft.
    std::size_t matched_bytes;  // Common prefix after the prompt, in bytes.
    std::size_t matched_draft_tokens;
    bool exact_match;

    [[nodiscard]] std::size_t rollback_byte() const noexcept {
        return token_offsets[rollback_token];
    }
};

// One workspace per concurrent caller. The vocabulary must outlive the workspace.
// Returned views expire on the next prepare, heal, reconcile or verify call.
// The previous reconciled_tokens span may be an input to that next call.
class SpeculativeHealReconciler {
public:
    SpeculativeHealReconciler(const Vocabulary& vocabulary, std::size_t max_window_bytes,
                              std::size_t max_tokens);
    SpeculativeHealReconciler(Vocabulary&&, std::size_t, std::size_t) = delete;

    // Rewind exactly 0, 1 or 2 prompt tokens. The mask is independent of the draft.
    [[nodiscard]] HealingPrefix prepare(Tokens prompt, std::size_t rewind);

    // Use the draft itself as the expected continuation.
    [[nodiscard]] std::optional<Reconciliation> heal(Tokens prompt, Tokens draft,
                                                     std::size_t rewind);

    // The suffix starts after the original prompt. No token may split the prefix.
    [[nodiscard]] std::optional<Reconciliation> reconcile(Tokens prompt, Tokens draft,
                                                          std::string_view verified_suffix,
                                                          std::size_t rewind);

    // Verifier tokens begin at the rewind point and fix the exact segmentation.
    [[nodiscard]] std::optional<Reconciliation> verify(Tokens prompt, Tokens draft,
                                                       Tokens verified_window,
                                                       std::size_t rewind);

    // Step zero is the first token after the retained prompt. Uses the last match.
    void write_step_mask(std::size_t step, std::span<MaskWord> out) const;

private:
    const Vocabulary& vocab_;
    std::string window_;
    std::vector<TokenId> next_;
    std::vector<MaskWord> mask_;
    std::vector<TokenId> tokens_;
    std::vector<TokenId> previous_tokens_;
    std::vector<std::size_t> offsets_;
    std::vector<DraftBoundary> boundaries_;
    std::size_t used_ = 0;
    std::size_t prefix_size_ = 0;
    std::size_t kept_ = 0;
    std::size_t count_ = 0;
    bool has_match_ = false;

    void begin(Tokens prompt, Tokens draft, std::size_t rewind);
    void append_bytes(std::string_view bytes);
    void emit(TokenId id);
    [[nodiscard]] TokenId candidates(std::size_t start, std::span<MaskWord> mask) const;
    void build_paths();
    [[nodiscard]] std::optional<Reconciliation> segment(Tokens prompt, Tokens draft);
    [[nodiscard]] Reconciliation align(Tokens prompt, Tokens draft);
};

} // namespace token_heal
