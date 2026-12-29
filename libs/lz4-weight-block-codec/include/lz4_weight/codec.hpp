// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace lz4_weight {

using Bytes = std::span<std::uint8_t>;
using Input = std::span<const std::uint8_t>;
using HashTable = std::span<std::uint32_t>;

enum class ErrorCode {
    ok,
    input_too_large,
    output_too_small,
    scratch_too_small,
    truncated_length,
    truncated_literals,
    truncated_offset,
    invalid_offset,
    length_overflow,
    invalid_block,
    invalid_width,
    incomplete_element,
    unsupported_backend,
    invalid_header,
    checksum_mismatch,
    size_mismatch
};

struct Result {
    ErrorCode error;
    std::size_t bytes_written; // Zero on error. Discard any partial output.
    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return error == ErrorCode::ok;
    }
};

// Pass disjoint input, output and scratch spans. No initialization is needed.
inline constexpr std::size_t hash_entries = 1u << 14;
inline constexpr std::size_t max_input_size = 0x7e000000u;

// Bounds return zero for unsupported sizes.
[[nodiscard]] constexpr std::size_t compress_bound(std::size_t n) noexcept {
    return n <= max_input_size ? n + n / 255 + 16 : 0;
}

[[nodiscard]] Result compress_block(Input src, Bytes dst, HashTable hash) noexcept;
[[nodiscard]] Result decompress_block(Input src, Bytes dst) noexcept;

enum class Backend { Auto, Scalar, AVX2 };
[[nodiscard]] bool avx2_available() noexcept;

// Width is 2 or 4. Each output plane retains the original byte order within it.
[[nodiscard]] ErrorCode byte_shuffle(Input src, Bytes dst, std::size_t width,
                                     Backend backend = Backend::Auto) noexcept;
[[nodiscard]] ErrorCode byte_unshuffle(Input src, Bytes dst, std::size_t width,
                                       Backend backend = Backend::Auto) noexcept;

[[nodiscard]] inline ErrorCode byte_shuffle_2(Input src, Bytes dst,
                                              Backend backend = Backend::Auto) noexcept {
    return byte_shuffle(src, dst, 2, backend);
}
[[nodiscard]] inline ErrorCode byte_shuffle_4(Input src, Bytes dst,
                                              Backend backend = Backend::Auto) noexcept {
    return byte_shuffle(src, dst, 4, backend);
}
[[nodiscard]] inline ErrorCode byte_unshuffle_2(Input src, Bytes dst,
                                                Backend backend = Backend::Auto) noexcept {
    return byte_unshuffle(src, dst, 2, backend);
}
[[nodiscard]] inline ErrorCode byte_unshuffle_4(Input src, Bytes dst,
                                                Backend backend = Backend::Auto) noexcept {
    return byte_unshuffle(src, dst, 4, backend);
}

struct SlabOptions {
    std::uint8_t width = 1;
    bool shuffle = false;
};

inline constexpr std::size_t slab_header_size = 14;
[[nodiscard]] constexpr std::size_t slab_bound(std::size_t n) noexcept {
    return n <= max_input_size ? slab_header_size + compress_bound(n) : 0;
}

// One complete slab per span. Shuffling requires raw-size temporary storage.
[[nodiscard]] Result compress_slab(Input src, Bytes dst, HashTable hash,
                                   SlabOptions options = {}, Bytes temporary = {},
                                   Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Result decompress_slab(Input src, Bytes dst, Bytes temporary = {},
                                     Backend backend = Backend::Auto) noexcept;

} // namespace lz4_weight
