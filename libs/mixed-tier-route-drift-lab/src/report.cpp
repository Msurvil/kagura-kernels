#include "route_drift/report.hpp"

#include <array>
#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <string_view>

namespace route_drift {
namespace {

constexpr std::array columns{
    "layer", "tokens", "jaccard", "recall_at_k", "top1", "weighted_jaccard", "rbo",
    "gate_l1", "cosine_distance", "mean_margin", "flip_rate", "margin_flip_r",
    "divergence", "cumulative_divergence", "delta", "spike", "amplification",
    "ever_flip_rate", "flip_after_flip", "flip_after_stable", "cascade_gap"
};

void write_table(std::ostream& out, std::span<const LayerSummary> layers, bool markdown) {
    std::ostringstream table;
    table.imbue(std::locale::classic());
    if (markdown) {
        table << std::fixed << std::setprecision(6);
    } else {
        table << std::setprecision(std::numeric_limits<double>::max_digits10);
    }
    const auto separator = markdown ? " | " : ",";
    const auto start = markdown ? "| " : "";
    const auto end = markdown ? " |\n" : "\n";
    table << start;
    for (std::size_t i = 0; i < columns.size(); ++i) {
        table << (i == 0 ? "" : separator) << columns[i];
    }
    table << end;
    if (markdown) {
        table << '|';
        for (std::size_t i = 0; i < columns.size(); ++i) {
            table << " ---: |";
        }
        table << '\n';
    }
    auto optional_field = [&](std::optional<double> number) {
        table << separator;
        if (number) {
            table << *number;
        } else if (markdown) {
            table << "n/a";
        }
    };
    for (const auto& layer : layers) {
        const auto& m = layer.mean;
        const auto counts = layer.margins.total();
        table << start << layer.layer << separator << counts.samples
              << separator << m.jaccard << separator << m.recall << separator << m.top1
              << separator << m.weighted_jaccard << separator << m.rbo
              << separator << m.gate_l1 << separator << m.cosine_distance
              << separator << layer.margins.mean_margin();
        optional_field(counts.probability());
        optional_field(layer.margins.correlation());
        table << separator << layer.divergence << separator << layer.cumulative_divergence
              << separator << layer.delta << separator << static_cast<int>(layer.spike);
        optional_field(layer.amplification);
        table << separator << layer.ever_flip_rate;
        optional_field(layer.after_flip.probability());
        optional_field(layer.after_stable.probability());
        optional_field(layer.cascade_gap());
        table << end;
    }
    const auto text = table.view();
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

} // namespace

void write_csv(std::ostream& out, std::span<const LayerSummary> layers) {
    write_table(out, layers, false);
}

void write_markdown(std::ostream& out, std::span<const LayerSummary> layers) {
    write_table(out, layers, true);
}

} // namespace route_drift
