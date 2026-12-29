#include "spec_sim/report.hpp"
#include "spec_sim/optimizer.hpp"
#include "detail.hpp"

#include <iomanip>
#include <locale>
#include <ostream>
#include <sstream>
#include <string>

namespace spec_sim {

namespace {

std::string escape_name(std::string_view name, Format format) {
    const bool csv = format == Format::csv;
    std::string escaped;
    if (csv) {
        escaped += '"';
    }
    for (char c : name) {
        if (csv && c == '"') {
            escaped += '"';
        } else if (!csv && (c == '|' || c == '\\')) {
            escaped += '\\';
        } else if (!csv && (c == '\n' || c == '\r')) {
            c = ' ';
        }
        escaped += c;
    }
    if (csv) {
        escaped += '"';
    }
    return escaped;
}

void write_row(std::ostream& out, Format format, const std::string& name,
               const Plan& plan, double ar_rate, bool pareto) {
    const bool csv = format == Format::csv;
    const char* sep = csv ? "," : " | ";
    std::ostringstream row;
    row.imbue(std::locale::classic());
    row << (csv ? "" : "| ") << name << sep << plan.allocation.draft_slots << sep
        << plan.allocation.target_slots << sep << plan.tree.depth() << sep
        << plan.tree.width() << sep << plan.tree.positions() << sep;
    if (plan.tree.depth() == 0) {
        row << "AR";
    } else {
        for (std::size_t i = 0; i < plan.tree.depth(); ++i) {
            if (i) {
                row << 'x';
            }
            row << plan.tree.children()[i];
        }
    }
    row << sep << std::fixed << std::setprecision(csv ? 6 : 2) << plan.tokens_per_second
        << sep << plan.tokens_per_second / ar_rate << sep << (pareto ? "yes" : "no")
        << (csv ? "\n" : " |\n");
    out << row.str();
}

} // namespace

void write_pareto(std::ostream& out, Format format, Hardware hardware,
                  std::span<const Tree> grid, std::span<const Regime> regimes,
                  bool frontier_only) {
    if (format == Format::csv) {
        out << "regime,draft_gpu_slots,target_slots,K,M,positions,fanouts,tok_s,speedup,pareto\n";
    } else {
        out << "| Regime | Draft slots S | Target slots | K | M | Positions | Fanouts | tok/s | Speedup | Pareto |\n"
               "|:---|---:|---:|---:|---:|---:|:---|---:|---:|:---|\n";
    }
    for (const auto& regime : regimes) {
        const Model model(hardware, regime.acceptance);
        const auto name = escape_name(regime.name, format);
        const auto ar = model.baseline();
        double record = 0.0;
        for (std::size_t s = 0; ; ++s) {
            auto plan = best_at_slots(model, grid, s);
            if (s == 0 && (!plan || detail::better(ar, *plan))) {
                plan = ar;
            }
            if (!plan) {
                break;
            }
            const bool pareto = plan->tokens_per_second > record;
            if (pareto) {
                record = plan->tokens_per_second;
            }
            if (pareto || !frontier_only) {
                write_row(out, format, name, *plan, ar.tokens_per_second, pareto);
            }
        }
    }
}

} // namespace spec_sim
