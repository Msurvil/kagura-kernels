#include "draft_overlap/report.hpp"

#include <iomanip>
#include <locale>
#include <ostream>

namespace draft_overlap {

void write_tradeoffs(std::ostream& destination, TableFormat format, Sweep sweep, Costs costs) {
    if (!destination) {
        throw std::ios_base::failure("trade-off output stream is unavailable");
    }
    // Keep the caller's flags, precision and locale intact.
    std::ostream out(destination.rdbuf());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.imbue(std::locale::classic());
    out << std::setprecision(10);
    const bool markdown = format == TableFormat::markdown;
    const char* separator = markdown ? " | " : ",";
    const auto row = [&](const auto& first, const auto&... rest) {
        out << (markdown ? "| " : "") << first;
        ((out << separator << rest), ...);
        out << (markdown ? " |\n" : "\n");
    };
    row("k_active", "h", "threads", "wddm_launch_us", "wddm_sync_us", "gpu_us", "cpu_us",
        "serial_us", "overlap_us", "exposed_cpu_us", "p_exposed", "speedup");
    if (markdown) {
        row("---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:");
    }
    const unsigned intervals = hit_intervals(sweep);
    visit_models(sweep, costs, [&](const LayerModel& model, const Costs& c) {
        for (unsigned i = 0; i <= intervals; ++i) {
            const double h = static_cast<double>(i) / intervals;
            const Metrics mean = model.binomial(h);
            row(model.active(), h, c.cpu_threads, c.wddm_launch_us, c.wddm_sync_us,
                mean.gpu_us, mean.cpu_us, mean.serial_us, mean.overlap_us,
                mean.exposed_cpu_us, mean.exposure_probability, mean.speedup());
        }
    });
}

} // namespace draft_overlap
