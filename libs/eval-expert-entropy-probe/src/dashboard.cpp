#include "entropy_probe/dashboard.hpp"

#include <iomanip>
#include <locale>
#include <sstream>

namespace entropy_probe {

std::string markdown_dashboard(const Probe& probe, Phase phase, Thresholds thresholds) {
    Analyzer analyzer(probe.experts(), thresholds);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    const char* label = phase == Phase::prefill ? "prefill" :
                        phase == Phase::decode ? "decode" : "all";
    out << "## Routing health (" << label << ")\n\n"
        << "| Layer | Routes | H (nats) | H norm | Effective | PPL/E | Gini | CV | "
           "Top 1 | Top 10% | Alpha | R^2 | Dead | Status |\n"
        << "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
           "---: | ---: | ---: | ---: | ---: | :--- |\n"
        << std::fixed << std::setprecision(4);
    for (std::size_t layer = 0; layer < probe.layers(); ++layer) {
        const auto stats = analyzer.analyze(probe, layer, phase);
        out << "| " << layer << " | ";
        if (!stats) {
            out << "0 | - | - | - | - | - | - | - | - | - | - | - | no data |\n";
            continue;
        }
        out << stats->total << " | " << stats->entropy << " | " << stats->normalized_entropy
            << " | " << stats->effective_experts << " | " << stats->normalized_perplexity
            << " | " << stats->gini << " | " << stats->cv << " | " << stats->top1_share
            << " | " << stats->top10pct_share << " | ";
        if (stats->zipf) {
            out << stats->zipf->alpha << " | ";
            if (stats->zipf->r_squared) {
                out << *stats->zipf->r_squared;
            } else {
                out << '-';
            }
        } else {
            out << "- | -";
        }
        out << " | " << stats->dead_count << " | ";
        if (stats->dead_count > 0) {
            out << "DEAD";
            if (stats->collapsed) {
                out << ", ";
            }
        }
        if (stats->collapsed) {
            out << "COLLAPSE";
        } else if (stats->dead_count == 0) {
            out << "OK";
        }
        out << " |\n";
    }
    return out.str();
}

} // namespace entropy_probe
