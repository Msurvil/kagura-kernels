// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace checksum {

// An unsupported request falls back to Scalar. backend() reports the active path.
enum class Crc32cBackend { Auto, Scalar, SSE42 };
enum class FastHashBackend { Auto, Scalar, AVX2 };

// Combine finalized checksums of adjacent byte sequences. len2 is in bytes.
[[nodiscard]] std::uint32_t crc32c_combine(std::uint32_t crc1, std::uint32_t crc2,
                                           std::uint64_t len2) noexcept;

// For both hashers, data may be null only for size == 0. finalize() is a
// snapshot: more updates may follow. reset() keeps the selected backend.
class Crc32cHasher {
public:
    explicit Crc32cHasher(Crc32cBackend backend = Crc32cBackend::Auto) noexcept;
    void update(const void* data, std::size_t size) noexcept;
    [[nodiscard]] std::uint32_t finalize() const noexcept { return ~state_; }
    void reset() noexcept { state_ = 0xffffffffu; }
    [[nodiscard]] Crc32cBackend backend() const noexcept { return backend_; }

    [[nodiscard]] static std::uint32_t combine(std::uint32_t crc1, std::uint32_t crc2,
                                               std::uint64_t len2) noexcept {
        return crc32c_combine(crc1, crc2, len2);
    }

private:
    Crc32cBackend backend_;
    std::uint32_t state_ = 0xffffffffu;
};

[[nodiscard]] std::uint32_t crc32c(const void* data, std::size_t size,
                                   Crc32cBackend backend = Crc32cBackend::Auto) noexcept;

// Original non-cryptographic 64-bit content hash. Distinct from XXH3.
class FastHash64 {
public:
    explicit FastHash64(FastHashBackend backend = FastHashBackend::Auto) noexcept;
    void update(const void* data, std::size_t size) noexcept;
    [[nodiscard]] std::uint64_t finalize() const noexcept;
    void reset() noexcept;
    [[nodiscard]] FastHashBackend backend() const noexcept { return backend_; }

private:
    std::array<std::uint64_t, 8> lanes_;
    std::array<std::byte, 64> tail_{};
    std::uint64_t length_;
    FastHashBackend backend_;
};

[[nodiscard]] std::uint64_t fast_hash64(const void* data, std::size_t size,
                                       FastHashBackend backend = FastHashBackend::Auto) noexcept;

} // namespace checksum
