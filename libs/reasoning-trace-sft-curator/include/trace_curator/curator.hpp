// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace trace_curator {

using Digest = std::array<std::uint8_t, 32>;
using Signature = std::array<std::uint32_t, 64>;

[[nodiscard]] Digest sha256(std::string_view bytes) noexcept;
[[nodiscard]] std::uint64_t xxh3(std::string_view bytes) noexcept;

enum class Role { system, user, reasoning, assistant, tool_call, tool_result };
struct Step {
    Role role;
    std::string text;
    bool failed = false;
    bool has_outcome = false; // For tool calls with an inline result.
};
struct Session {
    std::string repository;
    std::string topic;
    std::vector<Step> steps;
    std::uint32_t tokens = 0; // Zero requests estimation.
    bool truncated = false;
};

enum class ExactHash { xxh3, sha256 };
struct Config {
    std::size_t min_turns = 2;
    std::size_t min_chars = 80;
    double max_stub_ratio = 0.40;
    double max_repeat_ratio = 0.60;
    std::size_t error_streak = 2;
    double similarity = 0.80;
    ExactHash hash = ExactHash::xxh3;
    std::uint32_t context_len = 8192;
    double val_fraction = 0.10;
    std::uint64_t seed = 42;

    void validate() const;
};

struct Analysis {
    double quality_score = 1;
    std::vector<std::string_view> degraded_reasons;
    Signature signature{};
    std::uint64_t tokens = 0;
    [[nodiscard]] bool degraded() const noexcept { return !degraded_reasons.empty(); }
};

// Throws std::invalid_argument for a malformed record or incompatible schema.
[[nodiscard]] Session parse_session(std::string_view line);
[[nodiscard]] Analysis analyze(const Session& session, const Config& config = {});

enum class Match { unique, exact, near_duplicate };
class Deduplicator {
public:
    explicit Deduplicator(const Config& config = {});
    ~Deduplicator();
    // Only unique representatives enter the band index. Supply analyze(session).signature.
    [[nodiscard]] Match insert(const Session& session, const Signature& signature);
private:
    struct Index;
    std::unique_ptr<Index> index_;
};

struct Bin {
    std::uint32_t tokens = 0;
    std::vector<std::size_t> indices;
};
// Indices refer to the input span. All sizes must be in [1, capacity].
[[nodiscard]] std::vector<Bin> pack_ffd(std::span<const std::uint32_t> sizes,
                                        std::uint32_t capacity);

struct Stats {
    std::uint64_t lines = 0, malformed = 0, quarantined = 0, oversize = 0;
    std::uint64_t exact = 0, near_duplicates = 0, estimated = 0;
    std::uint64_t train_sessions = 0, val_sessions = 0;
    std::uint64_t train_bins = 0, val_bins = 0, packed_tokens = 0;
    double utilization = 0;
};

// Consumes input once. The output directory must have no existing result files.
[[nodiscard]] Stats curate(std::istream& input, const std::filesystem::path& output,
                           const Config& config = {});

} // namespace trace_curator
