// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

namespace kld {

inline constexpr std::size_t top_k = 64;
inline constexpr std::size_t record_bytes = 6 * top_k + 8;
inline constexpr std::size_t header_bytes = 48;
inline constexpr std::uint32_t default_shard_size = 1024;

struct Entry {
    std::uint32_t token_id;
    std::uint16_t fp16_logit;
    bool operator==(const Entry&) const = default;
};

// In-memory structs are never written as native object bytes.
struct Record {
    std::array<Entry, top_k> top;
    float full_logsumexp;
    float tail_prob;
    bool operator==(const Record&) const = default;
};

std::uint16_t to_fp16(float value) noexcept;
float from_fp16(std::uint16_t bits) noexcept;
Record make_record(std::span<const float> teacher_logits);
// For preselected entries, compute the canonical tail before calling validate().
float residual(const std::array<Entry, top_k>& top, float full_logsumexp,
               std::uint32_t vocab);
void validate(const Record& record, std::uint32_t vocab);
std::uint32_t crc32c(std::span<const std::byte> data) noexcept;

class Writer {
public:
    Writer(const std::filesystem::path& path, std::uint32_t vocab,
           std::uint32_t shard_size = default_shard_size);
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;
    void append(const Record& record);
    void append(std::span<const Record> records);
    // Finalizes checksums, count and header. An unfinished file is invalid.
    void finish();
    std::uint64_t size() const noexcept { return count_; }

private:
    void flush_shard();
    std::ofstream file_;
    std::uint32_t vocab_, shard_size_;
    std::uint64_t count_ = 0;
    std::vector<std::byte> shard_;
};

class Reader {
public:
    explicit Reader(const std::filesystem::path& path);
    std::uint32_t vocab() const noexcept { return vocab_; }
    std::uint64_t size() const noexcept { return count_; }
    std::uint32_t shard_size() const noexcept { return shard_size_; }
    Record at(std::uint64_t index);
    void read(std::uint64_t first, std::span<Record> output);
    std::vector<Record> slice(std::uint64_t first, std::size_t length);
    void verify_all();

private:
    void load_shard(std::uint64_t number);
    std::ifstream file_;
    std::uint32_t vocab_, shard_size_;
    std::uint64_t count_;
    std::uint64_t loaded_ = UINT64_MAX;
    std::vector<std::byte> shard_;
};

enum class Backend { Auto, Scalar, AVX2 };
enum class Tail { Lumped, Uniform };

struct Options {
    double temperature = 1.0;
    Tail tail = Tail::Lumped;
    Backend backend = Backend::Auto;
};

using Distribution = std::array<double, top_k + 1>;
bool avx2_available() noexcept;
// First 64 entries in record order, followed by total omitted mass.
// The omitted labels are equiprobable before temperature scaling.
Distribution probabilities(const Record& teacher, std::uint32_t vocab,
                           double temperature = 1.0);

// Inputs are unscaled logits or log-softmax values. Loss is in nats.
// The caller supplies one gradient element per logit.
double distill(const Record& teacher, std::span<const float> student,
               std::span<double> gradient, Options options = {});
// Dense, contiguous rows. Returns the sum of losses and its gradient.
double distill_batch(std::span<const Record> teachers, std::uint32_t vocab,
                     std::span<const float> students, std::span<double> gradients,
                     Options options = {});
// Compact logits in record order plus one independent tail logit. Temperature
// acts on the 65 buckets directly. Requires vocab > 64 and Tail::Lumped.
double distill_buckets(const Record& teacher, std::uint32_t vocab,
                       std::span<const float> student, std::span<double> gradient,
                       Options options = {});

} // namespace kld
