#include "leak_guard/report.hpp"

#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string_view>

namespace leak_guard {
namespace {

constexpr std::array<std::string_view, metric_count> names{
    "rss_bytes", "virtual_bytes", "fd_count", "vram_bytes", "close_wait_count"};

std::string_view status_name(Status status) noexcept {
    switch (status) {
    case Status::passed: return "passed";
    case Status::leaked: return "leaked";
    case Status::invalid_config: return "invalid_config";
    case Status::lifecycle_failed: return "lifecycle_failed";
    case Status::sampling_failed: return "sampling_failed";
    case Status::missing_metric: return "missing_metric";
    case Status::inconsistent_metrics: return "inconsistent_metrics";
    }
    return "unknown";
}

std::ostringstream make_stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha << std::setprecision(std::numeric_limits<double>::max_digits10);
    return out;
}

void write_delta(std::ostream& out, const MetricResult& metric) {
    if (metric.decreased()) {
        out << '-';
    }
    out << metric.delta_magnitude();
}

std::string_view verdict(const MetricResult& metric) noexcept {
    if (metric.slope_exceeded()) {
        return metric.delta_exceeded() ? "slope + delta" : "slope";
    }
    return metric.delta_exceeded() ? "delta" : "pass";
}

} // namespace

std::string to_json(const Report& report) {
    auto out = make_stream();
    out << "{\"schema_version\":1,\"status\":\"" << status_name(report.status)
        << "\",\"exit_code\":" << report.exit_code()
        << ",\"warmup_iterations\":" << report.config.warmup_iterations
        << ",\"measured_iterations\":" << report.config.measured_iterations
        << ",\"completed_warmups\":" << report.completed_warmups
        << ",\"completed_iterations\":" << report.completed_iterations
        << ",\"samples\":" << report.samples
        << ",\"require_vram\":" << report.config.require_vram
        << ",\"require_close_wait\":" << report.config.require_close_wait
        << ",\"metrics\":{";
    for (std::size_t i = 0; i < metric_count; ++i) {
        const auto& metric = report.metrics[i];
        if (i != 0) {
            out << ',';
        }
        out << '"' << names[i] << "\":{\"max_slope\":";
        if (std::isfinite(metric.max_slope)) {
            out << metric.max_slope;
        } else {
            out << "null";
        }
        out << ",\"max_delta\":" << metric.max_delta << ",\"observation\":";
        if (!metric.available) {
            out << "null";
        } else {
            out << "{\"start\":" << metric.start << ",\"end\":" << metric.end
                << ",\"delta\":";
            write_delta(out, metric);
            out << ",\"slope\":" << metric.slope
                << ",\"slope_exceeded\":" << metric.slope_exceeded()
                << ",\"delta_exceeded\":" << metric.delta_exceeded() << '}';
        }
        out << '}';
    }
    out << "}}";
    return out.str();
}

std::string to_markdown(const Report& report) {
    auto out = make_stream();
    out << "# Resource leak audit\n\n"
        << "Result **" << status_name(report.status) << "** (exit " << report.exit_code()
        << ")\n\nWarm-up cycles " << report.completed_warmups << '/'
        << report.config.warmup_iterations << ", measured cycles "
        << report.completed_iterations << '/' << report.config.measured_iterations
        << ", accepted samples " << report.samples << ".\n\n"
        << "VRAM required " << report.config.require_vram
        << ", CLOSE_WAIT required " << report.config.require_close_wait << ".\n\n"
        << "| Resource | Start | End | Delta | Max delta | Slope/iteration | Max slope | Result |\n"
        << "|---|---:|---:|---:|---:|---:|---:|---|\n";
    for (std::size_t i = 0; i < metric_count; ++i) {
        const auto& metric = report.metrics[i];
        out << "| " << names[i] << " | ";
        if (metric.available) {
            out << metric.start << " | " << metric.end << " | ";
            write_delta(out, metric);
            out << " | " << metric.max_delta << " | " << metric.slope << " | "
                << metric.max_slope << " | " << verdict(metric);
        } else {
            out << "- | - | - | " << metric.max_delta << " | - | " << metric.max_slope
                << (report.exit_code() == 2 ? " | incomplete" : " | skipped");
        }
        out << " |\n";
    }
    return out.str();
}

} // namespace leak_guard
