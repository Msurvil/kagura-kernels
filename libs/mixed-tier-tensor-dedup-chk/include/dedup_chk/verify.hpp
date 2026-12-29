#pragma once

#include "dedup_chk/archive.hpp"
#include "dedup_chk/hash.hpp"

#include <array>
#include <optional>
#include <string_view>

namespace dedup_chk {

struct Location {
    std::size_t archive; // Zero-based input ordinal.
    std::uint64_t offset;
    bool operator==(const Location&) const = default;
};

struct Reference {
    std::string_view name;
    Location secondary;
    Location primary;
    std::uint64_t byte_length;
    std::uint64_t fast_hash;
    Sha256::Digest sha256;
    bool operator==(const Reference&) const = default;
};

enum class Mismatch { missing, extra, shape, dtype, length, bytes };

struct Difference {
    std::string_view name;
    std::size_t archive;
    Mismatch reason; // Relative to input zero, independent of deduplication.
    bool operator==(const Difference&) const = default;
};

// Names refer to the input indexes. Copy names if keeping events beyond
// the lifetime of the archives. Do not modify the inputs during callbacks.
struct Sink {
    virtual ~Sink() = default;
    virtual void shared(const Reference&) {}
    virtual void different(const Difference&) {}
};

struct Stats {
    std::uint64_t shared_tensors = 0;
    std::uint64_t unique_tensors = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t duplicate_bytes = 0;
    std::uint64_t differences = 0;
    [[nodiscard]] double dedup_ratio() const noexcept {
        return total_bytes == 0 ? 0.0 : static_cast<double>(duplicate_bytes)
                                         / static_cast<double>(total_bytes);
    }
    bool operator==(const Stats&) const = default;
};

// Reusable workspace. Construction reserves bookkeeping for the largest run.
// Each instance serves one verification at a time.
class Verifier {
public:
    static constexpr std::size_t chunk_size = 64 * 1024;
    explicit Verifier(std::size_t archive_capacity);
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    [[nodiscard]] Stats verify(std::span<Archive> archives, Sink& sink);

    // Lower-level payload operations on descriptors from the input indexes.
    // equal_bytes ignores metadata and writes a digest only on success.
    [[nodiscard]] std::uint64_t fast_hash(Archive& input, const Tensor& tensor);
    [[nodiscard]] bool equal_bytes(Archive& left, const Tensor& a,
                                   Archive& right, const Tensor& b,
                                   Sha256::Digest* digest = nullptr);

private:
    struct Cursor {
        std::size_t archive;
        std::span<const Tensor> remaining;
    };
    struct Candidate {
        std::size_t archive;
        const Tensor* tensor;
        std::optional<std::uint64_t> hash;
        std::optional<Sha256::Digest> digest;
    };

    const Candidate* find_match(std::span<Archive> archives, Candidate& current);

    std::size_t capacity_;
    std::vector<Cursor> heap_;
    std::vector<Candidate> retained_;
    std::array<std::byte, chunk_size> left_;
    std::array<std::byte, chunk_size> right_;
};

} // namespace dedup_chk
