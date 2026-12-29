#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace dpo {

enum class Strategy { BestVsWorst, BestVsHardNegative, AllValidMargins };
enum class Verification { Unknown, Passed, Failed };
enum class Split { Train, Validation };

// Strings are borrowed UTF-8. IDs are unique within a canonical prompt hash.
struct Candidate {
    std::string_view prompt_hash;
    std::string_view id;
    std::string_view completion;
    double score = 0.0;
    std::uint32_t length = 0;
    Verification verification = Verification::Unknown;
    std::string_view prompt = {};
    std::string_view stratum = {};

    bool operator==(const Candidate&) const = default;
};

struct Config {
    Strategy strategy = Strategy::BestVsWorst;
    double min_margin = 0.0;
    double max_len_bias = 0.2;
    std::size_t max_pairs_per_prompt = 8;
    double validation_fraction = 0.1;
    std::uint64_t seed = 42;
};

constexpr double length_bias(std::uint32_t a, std::uint32_t b) noexcept {
    const auto longer = a > b ? a : b;
    const auto shorter = a > b ? b : a;
    return longer == 0 ? 0.0 : static_cast<double>(longer - shorter) / longer;
}

struct Pair {
    const Candidate* chosen;
    const Candidate* rejected;
    double weight = 1.0;
    Split split = Split::Train;

    double margin() const noexcept { return chosen->score - rejected->score; }
};

// Each edge is the inclusive lower bound of the next bin.
inline constexpr std::array margin_edges{0.1, 0.25, 0.5, 1.0, 2.0, 5.0};

struct Diagnostics {
    std::size_t input_candidates = 0;
    std::size_t unique_candidates = 0;
    std::size_t input_prompts = 0;
    std::size_t covered_prompts = 0;
    std::size_t validation_prompts = 0;
    std::size_t train_pairs = 0;
    std::size_t validation_pairs = 0;
    std::array<std::size_t, margin_edges.size() + 1> margin_histogram{};
    double mean_length_bias = 0.0;
    double length_correlation = 0.0;

    double prompt_coverage() const noexcept {
        if (input_prompts == 0) {
            return 0.0;
        }
        return static_cast<double>(covered_prompts) / static_cast<double>(input_prompts);
    }
};

struct DatasetView {
    std::span<const Pair> pairs;
    Diagnostics diagnostics;
};

class Builder {
public:
    // Sufficient capacity for input rows and emitted pairs avoids allocation in build().
    void reserve(std::size_t candidates, std::size_t pairs);

    // Views expire on the next build, reserve or destruction. The input records
    // and their strings must remain alive and unchanged while reading the view.
    [[nodiscard]] DatasetView build(std::span<const Candidate> candidates,
                                    const Config& config = {}) &;

private:
    struct Group {
        std::size_t begin;
        std::size_t end;
        std::size_t bucket;
        std::uint64_t rank;
        double remainder = 0.0;
    };

    void select(std::span<const Candidate*> group, const Config& config);
    std::size_t split(double fraction);

    std::vector<const Candidate*> rows_;
    std::vector<Pair> pairs_;
    std::vector<Group> groups_;
};

} // namespace dpo
