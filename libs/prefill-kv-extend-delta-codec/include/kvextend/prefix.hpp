#pragma once

#include "kvextend/hash.hpp"

#include <vector>

namespace kvextend {

struct Layout {
    std::uint32_t block_tokens = 128;
    std::uint32_t checkpoint_blocks = 8;
    bool operator==(const Layout&) const = default;
};

enum class ReuseKind { ExactHit, PureExtend, MidEditFork, ColdMiss };

struct BlockRange {
    std::size_t begin;
    std::size_t end;
    bool operator==(const BlockRange&) const = default;
};

struct Match {
    ReuseKind kind;
    std::size_t reused_tokens;
    BlockRange invalidated;
    std::span<const Token> delta_tokens;

    [[nodiscard]] std::size_t divergence_index() const noexcept { return reused_tokens; }
};

class Prefix {
public:
    explicit Prefix(std::span<const Token> tokens = {}, Layout layout = {});
    Prefix(const Prefix&) = default;
    Prefix(Prefix&& other) noexcept;
    Prefix& operator=(Prefix other) noexcept;

    [[nodiscard]] Layout layout() const noexcept { return layout_; }
    [[nodiscard]] std::span<const Token> tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const std::uint64_t> block_hashes() const noexcept { return hashes_; }
    [[nodiscard]] std::span<const Digest> checkpoints() const noexcept { return checkpoints_; }
    [[nodiscard]] Digest digest() const noexcept { return stream_.digest(); }

    // The returned delta borrows the request. Neither overload allocates.
    [[nodiscard]] Match match(std::span<const Token> request) const noexcept;
    [[nodiscard]] Match match(const Prefix& request) const noexcept;

    // Commit a complete new turn. The returned delta borrows this updated prefix.
    Match extend(std::span<const Token> request);

private:
    [[nodiscard]] Match compare(std::span<const Token> request, const Prefix* index) const noexcept;
    void append(std::span<const Token> suffix);
    void swap(Prefix& other) noexcept;

    Layout layout_;
    std::vector<Token> tokens_;
    std::vector<std::uint64_t> hashes_;
    std::vector<Digest> checkpoints_;
    Sha256 stream_;
};

} // namespace kvextend
