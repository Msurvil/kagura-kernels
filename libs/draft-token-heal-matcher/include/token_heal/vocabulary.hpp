#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace token_heal {

using TokenId = std::uint32_t;
using MaskWord = std::uint64_t;

[[nodiscard]] inline bool mask_contains(std::span<const MaskWord> mask, TokenId id) noexcept {
    return id / 64 < mask.size() && (mask[id / 64] & (MaskWord{1} << (id % 64))) != 0;
}

class Vocabulary {
public:
    // The vector index is the token ID. Duplicate byte strings keep distinct IDs.
    explicit Vocabulary(std::vector<std::string> pieces);

    [[nodiscard]] std::size_t size() const noexcept { return pieces_.size(); }
    [[nodiscard]] std::size_t mask_words() const noexcept {
        return size() / 64 + (size() % 64 != 0);
    }
    [[nodiscard]] std::string_view piece(TokenId id) const { return pieces_.at(id); }

    // Includes exact matches. The vocabulary owns the returned ID range.
    [[nodiscard]] std::span<const TokenId> find_all_extensions(std::string_view prefix) const noexcept;
    void write_prefix_mask(std::string_view prefix, std::span<MaskWord> out) const;

private:
    friend class SpeculativeHealReconciler;

    using Index = std::uint32_t;
    static constexpr Index missing = UINT32_MAX;
    struct Node {
        Index begin;
        Index end;
        Index first_child = 0;
        std::uint16_t count = 0;
        unsigned char label = 0;
    };

    std::vector<std::string> pieces_;
    std::vector<TokenId> order_;
    std::vector<Node> nodes_;

    [[nodiscard]] Index child(Index node, unsigned char byte) const noexcept;
    [[nodiscard]] std::span<const TokenId> terminals(Index node) const noexcept;
    void clear_mask(std::span<MaskWord> out) const;
    static void mark(std::span<MaskWord> out, std::span<const TokenId> ids) noexcept;
};

} // namespace token_heal
