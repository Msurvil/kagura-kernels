#include "traj_packer/audit.hpp"

#include <cstddef>

namespace traj_packer {
namespace {

double percentage(std::uint64_t part, std::uint64_t total) noexcept {
    if (total == 0) return 0.0;
    return 100.0 * static_cast<double>(part) / static_cast<double>(total);
}

// Assemble the decimal point explicitly so the process locale cannot change JSON.
std::string fixed_percent(double percent) {
    const auto hundredths = static_cast<std::uint32_t>(percent * 100.0 + 0.5);
    return std::to_string(hundredths / 100) + (hundredths % 100 < 10 ? ".0" : ".") +
           std::to_string(hundredths % 100);
}

} // namespace

std::uint64_t Audit::rejected_count() const noexcept {
    return input_count - accepted_count;
}

double Audit::accept_rate_pct() const noexcept {
    return percentage(accepted_count, input_count);
}

double Audit::utilization_pct() const noexcept {
    return percentage(accepted_tokens, bin_count * context);
}

double Audit::padding_savings_pct() const noexcept {
    const auto baseline_padding = accepted_count * context - accepted_tokens;
    return percentage((accepted_count - bin_count) * context, baseline_padding);
}

std::string Audit::json() const {
    std::string result = "{\n";
    result += "  \"context\": " + std::to_string(context) + ",\n";
    result += "  \"input_count\": " + std::to_string(input_count) + ",\n";
    result += "  \"accepted_count\": " + std::to_string(accepted_count) + ",\n";
    result += "  \"rejected_count\": " + std::to_string(rejected_count()) + ",\n";
    result += "  \"accept_rate_pct\": " + fixed_percent(accept_rate_pct()) + ",\n";
    result += "  \"accepted_tokens\": " + std::to_string(accepted_tokens) + ",\n";
    result += "  \"bin_count\": " + std::to_string(bin_count) + ",\n";
    result += "  \"utilization_pct\": " + fixed_percent(utilization_pct()) + ",\n";
    result += "  \"padding_savings_pct\": " + fixed_percent(padding_savings_pct()) + ",\n";
    result += "  \"reject_histogram\": {\n";
    for (std::size_t i = 0; i < reason_names.size(); ++i) {
        result += "    \"";
        result += reason_names[i].name;
        result += "\": " + std::to_string(reject_histogram[i]);
        result += (i + 1 == reason_names.size()) ? "\n" : ",\n";
    }
    result += "  }\n}\n";
    return result;
}

std::string Audit::markdown() const {
    std::string result = "# Curation audit\n\n| Metric | Value |\n|---|---:|\n";
    result += "| Context | " + std::to_string(context) + " |\n";
    result += "| Input | " + std::to_string(input_count) + " |\n";
    result += "| Accepted | " + std::to_string(accepted_count) + " |\n";
    result += "| Rejected | " + std::to_string(rejected_count()) + " |\n";
    result += "| Accept rate | " + fixed_percent(accept_rate_pct()) + "% |\n";
    result += "| Accepted tokens | " + std::to_string(accepted_tokens) + " |\n";
    result += "| Bins | " + std::to_string(bin_count) + " |\n";
    result += "| Utilization | " + fixed_percent(utilization_pct()) + "% |\n";
    result += "| Padding saved | " + fixed_percent(padding_savings_pct()) + "% |\n";
    result += "\n| Rejection reason | Records |\n|---|---:|\n";
    for (std::size_t i = 0; i < reason_names.size(); ++i) {
        result += "| `";
        result += reason_names[i].name;
        result += "` | " + std::to_string(reject_histogram[i]) + " |\n";
    }
    return result;
}

} // namespace traj_packer
