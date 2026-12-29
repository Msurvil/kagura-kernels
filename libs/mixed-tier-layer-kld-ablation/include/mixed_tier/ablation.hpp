#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mixed_tier_layer_kld {

enum class Precision { High, Mid, Low, Ultra };

std::string_view precision_name(Precision precision) noexcept;

struct Measurement {
    double kld = 0.0;
    double js_divergence = 0.0;
    double top1_flip_rate = 0.0;
    std::uint64_t bytes = 0;
};

struct PrecisionOption {
    std::string name;
    Measurement measurement;
};

struct LayerRecord {
    std::size_t layer_index = 0;
    std::vector<PrecisionOption> options;
};

class AblationTable {
public:
    AblationTable() = default;
    explicit AblationTable(std::vector<LayerRecord> records);

    void add_layer(LayerRecord record);
    [[nodiscard]] std::size_t layer_count() const noexcept { return records_.size(); }
    [[nodiscard]] const LayerRecord& layer(std::size_t index) const;
    [[nodiscard]] const std::vector<LayerRecord>& layers() const noexcept { return records_; }

private:
    std::vector<LayerRecord> records_;
};

struct ValidationResult {
    bool ok = false;
    std::string message;
};

ValidationResult validate_table(const AblationTable& table, bool require_uniform_precision_count = true);

struct Configuration {
    std::vector<std::size_t> option_indices;
    std::uint64_t total_bytes = 0;
    double total_kld = 0.0;
    double total_js_divergence = 0.0;
    double total_top1_flip_rate = 0.0;
};

Configuration evaluate_configuration(const AblationTable& table, std::span<const std::size_t> option_indices);

// Evaluates a single-layer or multi-layer ablation while all unlisted layers use baseline_option.
Configuration evaluate_subset(const AblationTable& table,
                              std::span<const std::size_t> layer_indices,
                              std::span<const std::size_t> option_indices,
                              std::size_t baseline_option = 0);

struct PairInteraction {
    std::size_t first_layer = 0;
    std::size_t second_layer = 0;
    double kld_delta = 0.0;
};

struct PromptSensitivity {
    std::vector<double> additive_kld;
    std::vector<PairInteraction> interactions;
};

struct RankStability {
    std::vector<std::size_t> order;
    std::vector<double> aggregate_scores;
    std::vector<std::vector<std::size_t>> prompt_orders;
    double mean_spearman = 0.0;
    double mean_kendall = 0.0;
};

RankStability rank_sensitivity(std::span<const PromptSensitivity> prompts, std::size_t layer_count);

struct ParetoPoint {
    std::uint64_t total_bytes = 0;
    double total_kld = 0.0;
    std::vector<std::size_t> option_indices;
};

std::vector<ParetoPoint> exact_pareto_frontier(const AblationTable& table,
                                               std::uint64_t byte_quantum = 1,
                                               std::uint64_t max_budget_bytes = 0);

struct GreedyStep {
    std::size_t layer_index = 0;
    std::size_t from_option = 0;
    std::size_t to_option = 0;
    std::uint64_t bytes_saved = 0;
    double kld_increase = 0.0;
    double kld_per_gib_saved = 0.0;
};

struct GreedyResult {
    Configuration configuration;
    std::vector<GreedyStep> steps;
};

GreedyResult greedy_marginal_kl_per_gib(const AblationTable& table, std::uint64_t target_bytes);

std::string csv_report(const AblationTable& table);
std::string json_report(const AblationTable& table);
void write_csv_report(const AblationTable& table, const std::filesystem::path& path);
void write_json_report(const AblationTable& table, const std::filesystem::path& path);

struct ConfidenceInterval {
    double mean = 0.0;
    double lower = 0.0;
    double upper = 0.0;
    std::size_t replicates = 0;
};

ConfidenceInterval bootstrap_mean_ci(std::span<const double> samples,
                                     std::size_t replicates = 2000,
                                     double confidence = 0.95,
                                     std::uint64_t seed = 0x5f3759dfULL);

} // namespace mixed_tier_layer_kld
