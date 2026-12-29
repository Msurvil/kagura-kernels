#pragma once

#include "kvextend/prefix.hpp"

namespace kvextend {

struct Checkpoint {
    std::uint64_t session_id = 0;
    Prefix prefix;
    std::vector<Byte> metadata{};
};

struct Decoded {
    Checkpoint checkpoint;
    std::size_t reused_tokens = 0;

    [[nodiscard]] std::span<const Token> delta_tokens() const noexcept {
        return checkpoint.prefix.tokens().subspan(reused_tokens);
    }
};

// Omit base for a standalone snapshot. Delta frames bind to a specific
// session, layout and previous token history. Invalid frames throw invalid_argument.
[[nodiscard]] std::vector<Byte> encode(const Checkpoint& current,
                                       const Checkpoint* base = nullptr);
[[nodiscard]] Decoded decode(std::span<const Byte> frame,
                             const Checkpoint* base = nullptr);

} // namespace kvextend
