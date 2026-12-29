#include "mixed_tier/ablation.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace mixed_tier_layer_kld {
namespace {

constexpr double kBytesPerGiB = 1073741824.0;
constexpr double kEpsilon = 1e-12;

bool finite_nonnegative(double value) {
    return std::isfinite(value) && value >= 0.0;
}

bool lexicographically_less(const std::vector<std::size_t>& lhs,
                            const std::vector<std::size_t>& rhs) {
    return std::lexicographical_compare(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
}

bool better_point(const ParetoPoint& candidate, const ParetoPoint& current) {
    if (candidate.total_kld < current.total_kld) {
        return true;
    }
    if (candidate.total_kld == current.total_kld && candidate.total_bytes < current.total_bytes) {
        return true;
    }
    if (candidate.total_kld == current.total_kld && candidate.total_bytes == current.total_bytes) {
        return lexicographically_less(candidate.option_indices, current.option_indices);
    }
    return false;
}

std::uint64_t budget_bucket(std::uint64_t bytes, std::uint64_t quantum) {
    return bytes / quantum + (bytes % quantum != 0 ? 1U : 0U);
}

double percentile(std::vector<double>& values, double probability) {
    std::sort(values.begin(), values.end());
    const double position = probability * static_cast<double>(values.size() - 1U);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower);
    return values[lower] + (values[upper] - values[lower]) * fraction;
}

double spearman(const std::vector<std::size_t>& lhs, const std::vector<std::size_t>& rhs) {
    if (lhs.size() < 2U) {
        return 1.0;
    }
    std::vector<std::size_t> lhs_rank(lhs.size());
    std::vector<std::size_t> rhs_rank(rhs.size());
    for (std::size_t rank = 0; rank < lhs.size(); ++rank) {
        lhs_rank[lhs[rank]] = rank;
        rhs_rank[rhs[rank]] = rank;
    }
    double squared_difference = 0.0;
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        const double difference = static_cast<double>(lhs_rank[index]) -
                                  static_cast<double>(rhs_rank[index]);
        squared_difference += difference * difference;
    }
    const double n = static_cast<double>(lhs.size());
    return 1.0 - (6.0 * squared_difference) / (n * (n * n - 1.0));
}

double kendall(const std::vector<std::size_t>& lhs, const std::vector<std::size_t>& rhs) {
    if (lhs.size() < 2U) {
        return 1.0;
    }
    std::vector<std::size_t> lhs_rank(lhs.size());
    std::vector<std::size_t> rhs_rank(rhs.size());
    for (std::size_t rank = 0; rank < lhs.size(); ++rank) {
        lhs_rank[lhs[rank]] = rank;
        rhs_rank[rhs[rank]] = rank;
    }
    std::int64_t concordant_minus_discordant = 0;
    for (std::size_t first = 0; first < lhs.size(); ++first) {
        for (std::size_t second = first + 1U; second < lhs.size(); ++second) {
            const bool lhs_order = lhs_rank[first] < lhs_rank[second];
            const bool rhs_order = rhs_rank[first] < rhs_rank[second];
            concordant_minus_discordant += lhs_order == rhs_order ? 1 : -1;
        }
    }
    const double pairs = static_cast<double>(lhs.size() * (lhs.size() - 1U) / 2U);
    return static_cast<double>(concordant_minus_discordant) / pairs;
}

std::string json_escape(std::string_view value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const char character : value) {
        switch (character) {
        case '\\': escaped += "\\\\"; break;
        case '"': escaped += "\\\""; break;
        case '\n': escaped += "\\n"; break;
        case '\r': escaped += "\\r"; break;
        case '\t': escaped += "\\t"; break;
        default: escaped += character; break;
        }
    }
    return escaped;
}

} // namespace

std::string_view precision_name(Precision precision) noexcept {
    switch (precision) {
    case Precision::High: return "High";
    case Precision::Mid: return "Mid";
    case Precision::Low: return "Low";
    case Precision::Ultra: return "Ultra";
    }
    return "Unknown";
}

AblationTable::AblationTable(std::vector<LayerRecord> records) : records_(std::move(records)) {}

void AblationTable::add_layer(LayerRecord record) { records_.push_back(std::move(record)); }

const LayerRecord& AblationTable::layer(std::size_t index) const {
    if (index >= records_.size()) {
        throw std::out_of_range("layer index is outside the ablation table");
    }
    return records_[index];
}

ValidationResult validate_table(const AblationTable& table, bool require_uniform_precision_count) {
    if (table.layer_count() == 0U) {
        return {true, "ok"};
    }
    const std::size_t expected_options = table.layer(0).options.size();
    if (expected_options == 0U) {
        return {false, "layer 0 has no precision options"};
    }
    for (std::size_t position = 0; position < table.layer_count(); ++position) {
        const auto& layer = table.layer(position);
        if (layer.layer_index != position) {
            return {false, "layer indices must be contiguous and start at zero"};
        }
        if (layer.options.empty()) {
            return {false, "a layer has no precision options"};
        }
        if (require_uniform_precision_count && layer.options.size() != expected_options) {
            return {false, "layers must have the same number of precision options"};
        }
        for (const auto& option : layer.options) {
            if (option.name.empty()) {
                return {false, "precision option names must not be empty"};
            }
            const auto& measurement = option.measurement;
            if (!finite_nonnegative(measurement.kld) ||
                !finite_nonnegative(measurement.js_divergence) ||
                !finite_nonnegative(measurement.top1_flip_rate)) {
                return {false, "measurements must be finite and non-negative"};
            }
            if (measurement.top1_flip_rate > 1.0) {
                return {false, "top-1 flip rates must be at most one"};
            }
        }
    }
    return {true, "ok"};
}

Configuration evaluate_configuration(const AblationTable& table,
                                      std::span<const std::size_t> option_indices) {
    if (option_indices.size() != table.layer_count()) {
        throw std::invalid_argument("one precision option is required for every layer");
    }
    const auto validation = validate_table(table, false);
    if (!validation.ok) {
        throw std::invalid_argument(validation.message);
    }
    Configuration configuration;
    configuration.option_indices.assign(option_indices.begin(), option_indices.end());
    for (std::size_t layer_index = 0; layer_index < table.layer_count(); ++layer_index) {
        const auto option_index = option_indices[layer_index];
        const auto& options = table.layer(layer_index).options;
        if (option_index >= options.size()) {
            throw std::out_of_range("precision option index is outside a layer");
        }
        const auto& measurement = options[option_index].measurement;
        if (configuration.total_bytes > std::numeric_limits<std::uint64_t>::max() - measurement.bytes) {
            throw std::overflow_error("total byte footprint overflow");
        }
        configuration.total_bytes += measurement.bytes;
        configuration.total_kld += measurement.kld;
        configuration.total_js_divergence += measurement.js_divergence;
        configuration.total_top1_flip_rate += measurement.top1_flip_rate;
    }
    return configuration;
}

Configuration evaluate_subset(const AblationTable& table,
                              std::span<const std::size_t> layer_indices,
                              std::span<const std::size_t> option_indices,
                              std::size_t baseline_option) {
    if (layer_indices.size() != option_indices.size()) {
        throw std::invalid_argument("subset layer and option lists must have equal length");
    }
    const auto validation = validate_table(table, false);
    if (!validation.ok) {
        throw std::invalid_argument(validation.message);
    }
    std::vector<std::size_t> assignment(table.layer_count(), baseline_option);
    std::vector<bool> assigned(table.layer_count(), false);
    for (std::size_t position = 0; position < layer_indices.size(); ++position) {
        const auto layer_index = layer_indices[position];
        if (layer_index >= table.layer_count()) {
            throw std::out_of_range("subset layer index is outside the ablation table");
        }
        if (assigned[layer_index]) {
            throw std::invalid_argument("a subset layer may only be assigned once");
        }
        if (baseline_option >= table.layer(layer_index).options.size() ||
            option_indices[position] >= table.layer(layer_index).options.size()) {
            throw std::out_of_range("subset precision option is outside a layer");
        }
        assigned[layer_index] = true;
        assignment[layer_index] = option_indices[position];
    }
    for (std::size_t layer = 0; layer < table.layer_count(); ++layer) {
        if (baseline_option >= table.layer(layer).options.size()) {
            throw std::out_of_range("baseline precision option is outside a layer");
        }
    }
    return evaluate_configuration(table, assignment);
}

RankStability rank_sensitivity(std::span<const PromptSensitivity> prompts, std::size_t layer_count) {
    RankStability result;
    result.aggregate_scores.assign(layer_count, 0.0);
    if (prompts.empty() || layer_count == 0U) {
        result.order.resize(layer_count);
        std::iota(result.order.begin(), result.order.end(), 0U);
        return result;
    }

    std::vector<std::vector<double>> prompt_scores;
    prompt_scores.reserve(prompts.size());
    for (const auto& prompt : prompts) {
        if (prompt.additive_kld.size() != layer_count) {
            throw std::invalid_argument("every prompt must provide one additive score per layer");
        }
        std::vector<double> scores = prompt.additive_kld;
        for (const auto& interaction : prompt.interactions) {
            if (interaction.first_layer >= layer_count || interaction.second_layer >= layer_count ||
                interaction.first_layer == interaction.second_layer ||
                !std::isfinite(interaction.kld_delta)) {
                throw std::invalid_argument("invalid pairwise interaction");
            }
            scores[interaction.first_layer] += interaction.kld_delta;
            scores[interaction.second_layer] += interaction.kld_delta;
        }
        for (const double score : scores) {
            if (!std::isfinite(score)) {
                throw std::invalid_argument("sensitivity scores must be finite");
            }
        }
        prompt_scores.push_back(std::move(scores));
    }
    for (const auto& scores : prompt_scores) {
        for (std::size_t layer = 0; layer < layer_count; ++layer) {
            result.aggregate_scores[layer] += scores[layer] / static_cast<double>(prompt_scores.size());
        }
    }
    result.order.resize(layer_count);
    std::iota(result.order.begin(), result.order.end(), 0U);
    std::sort(result.order.begin(), result.order.end(), [&](std::size_t lhs, std::size_t rhs) {
        if (result.aggregate_scores[lhs] != result.aggregate_scores[rhs]) {
            return result.aggregate_scores[lhs] > result.aggregate_scores[rhs];
        }
        return lhs < rhs;
    });
    result.prompt_orders.reserve(prompt_scores.size());
    for (const auto& scores : prompt_scores) {
        std::vector<std::size_t> order(layer_count);
        std::iota(order.begin(), order.end(), 0U);
        std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
            if (scores[lhs] != scores[rhs]) {
                return scores[lhs] > scores[rhs];
            }
            return lhs < rhs;
        });
        result.mean_spearman += spearman(order, result.order) /
                                static_cast<double>(prompt_scores.size());
        result.mean_kendall += kendall(order, result.order) /
                               static_cast<double>(prompt_scores.size());
        result.prompt_orders.push_back(std::move(order));
    }
    return result;
}

std::vector<ParetoPoint> exact_pareto_frontier(const AblationTable& table,
                                               std::uint64_t byte_quantum,
                                               std::uint64_t max_budget_bytes) {
    if (byte_quantum == 0U) {
        throw std::invalid_argument("byte quantum must be positive");
    }
    const auto validation = validate_table(table, false);
    if (!validation.ok) {
        throw std::invalid_argument(validation.message);
    }
    std::map<std::uint64_t, ParetoPoint> states;
    states.emplace(0U, ParetoPoint{});
    for (std::size_t layer_index = 0; layer_index < table.layer_count(); ++layer_index) {
        std::map<std::uint64_t, ParetoPoint> next;
        for (const auto& state_entry : states) {
            const auto& state = state_entry.second;
            for (std::size_t option_index = 0;
                 option_index < table.layer(layer_index).options.size(); ++option_index) {
                const auto& measurement = table.layer(layer_index).options[option_index].measurement;
                if (state.total_bytes > std::numeric_limits<std::uint64_t>::max() - measurement.bytes) {
                    throw std::overflow_error("total byte footprint overflow");
                }
                ParetoPoint candidate = state;
                candidate.total_bytes += measurement.bytes;
                candidate.total_kld += measurement.kld;
                candidate.option_indices.push_back(option_index);
                if (max_budget_bytes != 0U && candidate.total_bytes > max_budget_bytes) {
                    continue;
                }
                const auto bucket = budget_bucket(candidate.total_bytes, byte_quantum);
                const auto found = next.find(bucket);
                if (found == next.end() || better_point(candidate, found->second)) {
                    next[bucket] = std::move(candidate);
                }
            }
        }
        states = std::move(next);
        if (states.empty()) {
            return {};
        }
        std::map<std::uint64_t, ParetoPoint> pruned;
        double best_kld = std::numeric_limits<double>::infinity();
        for (auto& entry : states) {
            auto& point = entry.second;
            if (point.total_kld < best_kld) {
                best_kld = point.total_kld;
                pruned.emplace(entry.first, std::move(point));
            }
        }
        states = std::move(pruned);
    }
    std::vector<ParetoPoint> result;
    result.reserve(states.size());
    for (auto& entry : states) {
        result.push_back(std::move(entry.second));
    }
    std::sort(result.begin(), result.end(), [](const ParetoPoint& lhs, const ParetoPoint& rhs) {
        if (lhs.total_bytes != rhs.total_bytes) {
            return lhs.total_bytes < rhs.total_bytes;
        }
        if (lhs.total_kld != rhs.total_kld) {
            return lhs.total_kld < rhs.total_kld;
        }
        return lexicographically_less(lhs.option_indices, rhs.option_indices);
    });
    return result;
}

GreedyResult greedy_marginal_kl_per_gib(const AblationTable& table, std::uint64_t target_bytes) {
    const auto validation = validate_table(table, false);
    if (!validation.ok) {
        throw std::invalid_argument(validation.message);
    }
    GreedyResult result;
    result.configuration.option_indices.resize(table.layer_count(), 0U);
    for (std::size_t layer = 0; layer < table.layer_count(); ++layer) {
        const auto& options = table.layer(layer).options;
        auto largest = std::size_t{0};
        for (std::size_t option = 1; option < options.size(); ++option) {
            if (options[option].measurement.bytes > options[largest].measurement.bytes ||
                (options[option].measurement.bytes == options[largest].measurement.bytes &&
                 options[option].measurement.kld < options[largest].measurement.kld)) {
                largest = option;
            }
        }
        result.configuration.option_indices[layer] = largest;
    }
    result.configuration = evaluate_configuration(table, result.configuration.option_indices);
    while (result.configuration.total_bytes > target_bytes) {
        bool found = false;
        GreedyStep best{};
        double best_ratio = std::numeric_limits<double>::infinity();
        for (std::size_t layer = 0; layer < table.layer_count(); ++layer) {
            const auto current = result.configuration.option_indices[layer];
            const auto& options = table.layer(layer).options;
            for (std::size_t candidate = 0; candidate < options.size(); ++candidate) {
                const auto current_bytes = options[current].measurement.bytes;
                const auto candidate_bytes = options[candidate].measurement.bytes;
                if (candidate_bytes >= current_bytes) {
                    continue;
                }
                const auto saved = current_bytes - candidate_bytes;
                const double increase = options[candidate].measurement.kld -
                                        options[current].measurement.kld;
                const double ratio = increase / (static_cast<double>(saved) / kBytesPerGiB);
                if (!found || ratio < best_ratio - kEpsilon ||
                    (std::abs(ratio - best_ratio) <= kEpsilon &&
                     std::pair{layer, candidate} < std::pair{best.layer_index, best.to_option})) {
                    found = true;
                    best_ratio = ratio;
                    best = GreedyStep{layer, current, candidate, saved, increase, ratio};
                }
            }
        }
        if (!found) {
            break;
        }
        result.steps.push_back(best);
        result.configuration.option_indices[best.layer_index] = best.to_option;
        result.configuration = evaluate_configuration(table, result.configuration.option_indices);
    }
    return result;
}

std::string csv_report(const AblationTable& table) {
    const auto csv_escape = [](std::string_view value) {
        if (value.find_first_of(",\"\r\n") == std::string_view::npos) {
            return std::string(value);
        }
        std::string escaped{"\""};
        for (const char character : value) {
            if (character == '"') {
                escaped += "\"\"";
            } else {
                escaped += character;
            }
        }
        escaped += '"';
        return escaped;
    };
    std::ostringstream output;
    output << "layer,precision,precision_index,kld,js_divergence,top1_flip_rate,bytes\n";
    output << std::setprecision(17);
    for (std::size_t layer = 0; layer < table.layer_count(); ++layer) {
        const auto& record = table.layer(layer);
        for (std::size_t option = 0; option < record.options.size(); ++option) {
            const auto& value = record.options[option];
            output << record.layer_index << ',' << csv_escape(value.name) << ',' << option << ','
                   << value.measurement.kld << ',' << value.measurement.js_divergence << ','
                   << value.measurement.top1_flip_rate << ',' << value.measurement.bytes << '\n';
        }
    }
    return output.str();
}

std::string json_report(const AblationTable& table) {
    std::ostringstream output;
    output << std::setprecision(17) << "{\"layers\":[";
    for (std::size_t layer = 0; layer < table.layer_count(); ++layer) {
        if (layer != 0U) {
            output << ',';
        }
        const auto& record = table.layer(layer);
        output << "{\"layer\":" << record.layer_index << ",\"options\":[";
        for (std::size_t option = 0; option < record.options.size(); ++option) {
            if (option != 0U) {
                output << ',';
            }
            const auto& value = record.options[option];
            output << "{\"name\":\"" << json_escape(value.name) << "\",\"kld\":"
                   << value.measurement.kld << ",\"js_divergence\":"
                   << value.measurement.js_divergence << ",\"top1_flip_rate\":"
                   << value.measurement.top1_flip_rate << ",\"bytes\":"
                   << value.measurement.bytes << '}';
        }
        output << "]}";
    }
    output << "]}";
    return output.str();
}

void write_csv_report(const AblationTable& table, const std::filesystem::path& path) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("could not open CSV report path");
    }
    output << csv_report(table);
    if (!output) {
        throw std::runtime_error("could not write CSV report");
    }
}

void write_json_report(const AblationTable& table, const std::filesystem::path& path) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("could not open JSON report path");
    }
    output << json_report(table);
    if (!output) {
        throw std::runtime_error("could not write JSON report");
    }
}

ConfidenceInterval bootstrap_mean_ci(std::span<const double> samples,
                                     std::size_t replicates,
                                     double confidence,
                                     std::uint64_t seed) {
    if (samples.empty()) {
        throw std::invalid_argument("bootstrap requires at least one sample");
    }
    if (replicates == 0U || !(confidence > 0.0 && confidence < 1.0)) {
        throw std::invalid_argument("bootstrap replicates and confidence are invalid");
    }
    for (const double sample : samples) {
        if (!std::isfinite(sample)) {
            throw std::invalid_argument("bootstrap samples must be finite");
        }
    }
    ConfidenceInterval result;
    result.replicates = replicates;
    result.mean = std::accumulate(samples.begin(), samples.end(), 0.0) /
                  static_cast<double>(samples.size());
    std::mt19937_64 generator(seed);
    std::uniform_int_distribution<std::size_t> index_distribution(0U, samples.size() - 1U);
    std::vector<double> means;
    means.reserve(replicates);
    for (std::size_t replicate = 0; replicate < replicates; ++replicate) {
        double sum = 0.0;
        for (std::size_t sample = 0; sample < samples.size(); ++sample) {
            sum += samples[index_distribution(generator)];
        }
        means.push_back(sum / static_cast<double>(samples.size()));
    }
    const double alpha = (1.0 - confidence) / 2.0;
    result.lower = percentile(means, alpha);
    result.upper = percentile(means, 1.0 - alpha);
    return result;
}

} // namespace mixed_tier_layer_kld
