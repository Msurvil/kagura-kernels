#pragma once

#include "ragged/types.hpp"

namespace ragged {

// Writes B+1 entries, starting at zero. The final entry is the packed row count.
[[nodiscard]] status build_offsets(std::span<const index> seq_lens,
                                   std::span<index> cu_seqlens) noexcept;

// All three outputs are caller-owned. No outputs are changed on error.
[[nodiscard]] status build_metadata(std::span<const index> seq_lens,
                                    std::span<index> cu_seqlens,
                                    std::span<index> token_seq_id,
                                    std::span<index> position_ids) noexcept;

} // namespace ragged
